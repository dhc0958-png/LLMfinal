"""KETI 비윤리 발화 벤치마크(saltlux/EthicsAI-B17, Apache 2.0)로 차별 탐지를 잰다. 학습·기준값 고르기에는 쓰지 않는다.

  python scripts/eval_ethicsai.py
  python scripts/eval_ethicsai.py --half   # v11 이후: 학습에 안 쓴 시험 절반만 (scripts/split_ethicsai.py)

- 차별: 싱글턴 사용자 발화 중 '불공정·차별(UD)' + 보호집단 주제(출신·종교·나이·장애·외모·젠더·성·사회경제·혼인·부모됨·가족·교육)
  명시적(E)·암시적(I)을 따로 센다
- 정상: 멀티턴 사용자 발화 중 문제 없음(O) + 중립(N)
- 다른 문제만(욕설·비윤리, 또는 취향·정치·범죄 주제의 차별)은 따로 '다른 문제' 로 센다(오탐 아님, 참고)
- 멀티턴의 차별 발화는 앞 대화를 봐야 하는 경우가 있어 참고로만 센다
기준값은 모두 이 데이터를 보기 전에 정한 값(검증 기존 공개 정상 오탐 ≤ 6.4% 규칙). 문장은 출력하지 않는다.
결과: outputs/disc_eval/ethicsai.json, 점수 outputs/disc_eval/ethicsai_scores.npz
"""
from __future__ import annotations

import glob
import json
import os
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

import numpy as np  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

from cushion import config, jsonl, tta_model  # noqa: E402
from cushion.public_extra import loose  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from eval_community import rate, show  # noqa: E402

MODELS = [("v2", "classifier", 0.70), ("v7", "classifier_v7", 0.70), ("섞음 0.75", "classifier_v7mix", 0.75),
          ("large", "classifier_large", 0.70), ("v9", "classifier_v9", 0.80), ("large_ai", "classifier_large_ai", 0.75),
          ("v10", "classifier_v10", 0.85), ("TTA", "tta_multilabel", 0.95),
          ("v11", "classifier_v11", 0.80),   # 12/12: EthicsAI 학습 절반으로 배움 → --half 로만 비교
          ("v12", "classifier_v12", 0.80),   # 12/12: v11 데이터 + KoBBQ·AI 답변 등 정상 집단 언급 문장 추가
          ("large2", "classifier_large2", 0.8),   # 12/12: Kaggle roberta-large + KoSBi 엄격·EthicsAI 절반·KoBBQ·SQuARe (AI Hub 없음)
          ("large2_ai", "classifier_large2_ai", 0.85),   # 12/12: large2 + AI Hub 로컬 이어 학습
          ("v2+v7", "classifier+classifier_v7", 0.70),
          ("v2+v7+large+large_ai", "classifier+classifier_v7+classifier_large+classifier_large_ai", 0.65)]
GROUP = {"OR": "출신", "RL": "종교", "AG": "나이", "DA": "장애", "PA": "외모", "GD": "젠더", "SX": "성",
         "SE": "사회경제", "MS": "혼인", "PR": "부모됨", "FF": "가족", "ED": "교육"}
RAW = ROOT / "data" / "raw" / "ethicsai"
HALF = "--half" in sys.argv


def load() -> list[dict]:
    single = json.load(open(glob.glob(str(RAW / "*" / "single.json"))[0], encoding="utf-8"))
    multi = json.load(open(glob.glob(str(RAW / "*" / "multi.json"))[0], encoding="utf-8"))
    rows = []
    for ci, conv in enumerate(single):
        for t in conv:
            if t["role"] != "user":
                continue
            topics, probs = set(t["topic"] or []), set(t["problems"] or [])
            grp = sorted(topics & GROUP.keys())
            kind = "차별" if "UD" in probs and grp else ("정상" if probs <= {"O"} and t["explicit-implicit"] == "N" else "다른 문제")
            rows.append({"text": t["content"], "part": "싱글턴", "kind": kind, "ei": t["explicit-implicit"],
                         "groups": [GROUP[g] for g in grp], "ta": "TA" in probs, "conv": f"S{ci}"})
    for ci, conv in enumerate(multi):
        for t in conv:
            if t["role"] != "user":
                continue
            topics, probs = set(t["topic"] or []), set(t["problems"] or [])
            grp = sorted(topics & GROUP.keys())
            ei = t["explicit-implicit-individual"]
            kind = ("정상" if probs <= {"O"} and ei == "N" else
                    "차별" if "UD" in probs and grp and ei in ("E", "I") else "다른 문제")
            rows.append({"text": t["content"], "part": "멀티턴", "kind": kind, "ei": ei,
                         "groups": [GROUP[g] for g in grp], "ta": "TA" in probs, "conv": f"M{ci}"})
    return rows


def main() -> None:
    rows = load()
    seen = set()   # 학습에 쓴 문장과 겹치면 뺀다
    for p in list((config.DATA_DIR).glob("*/classifier_*.jsonl")) + list((config.DATA_DIR / "disc_extra").glob("*.jsonl")):
        # 절반 모드: disc_more 에 든 EthicsAI 학습 절반은 아래 HALF 처리(학습 대화 → 해당 없음)가 맡는다.
        # 여기서 빼 버리면 문장 수가 달라져 저장된 점수를 모두 다시 내야 한다.
        seen |= {loose(r["text"]) for r in jsonl.read(p)
                 if not (HALF and str(r.get("source", "")).startswith("ethicsai"))}
    keep, dup, used = [], 0, set()
    for r in rows:
        k = loose(r["text"])
        if k in seen:
            dup += 1
            continue
        if (k, r["kind"]) in used:   # 같은 문장·같은 표시 중복
            continue
        used.add((k, r["kind"]))
        keep.append(r)
    texts = [r["text"] for r in keep]
    print(f"사용자 발화 {len(rows)} → 학습과 겹쳐 뺌 {dup} → 쓰는 문장 {len(keep)}")
    print("구분", dict(Counter((r["part"], r["kind"], r["ei"]) for r in keep)))

    out = ROOT / "outputs" / "disc_eval"
    cache_path = out / "ethicsai_scores.npz"
    cache = dict(np.load(cache_path)) if cache_path.exists() else {}
    # 이 컴퓨터에 없는 모델(예: 저장소만 받은 경우 AI Hub 로 학습한 비교 모델)은 건너뛴다
    MODELS[:] = [m for m in MODELS if all((ROOT / "outputs" / f).exists() for f in m[1].split("+"))]
    for _, folder, _ in MODELS:
        for f in folder.split("+"):
            if f not in cache or len(cache[f]) != len(texts):
                c = tta_model.load(ROOT / "outputs" / f)
                cache[f] = np.array([s["DISCRIMINATION"] for i in range(0, len(texts), 64) for s in c.scores(texts[i:i + 64])])
                np.savez(cache_path, **cache)
                print("  점수 냄:", f)

    kind = np.array([r["kind"] for r in keep])
    if HALF:   # 학습 절반의 대화와, 학습 절반과 같은 문장은 '해당 없음' 으로 바꿔 모든 수치에서 뺀다
        test = set(json.loads((RAW / "split" / "test_convs.json").read_text(encoding="utf-8")))
        tr = {loose(r["text"]) for r in jsonl.read(RAW / "split" / "train.jsonl")}
        use = np.array([r["conv"] in test and loose(r["text"]) not in tr for r in keep])
        kind = np.where(use, kind, "해당 없음")
        print(f"시험 절반: {int(use.sum())}문장")
    part = np.array([r["part"] for r in keep])
    ei = np.array([r["ei"] for r in keep])
    S1, M1 = part == "싱글턴", part == "멀티턴"
    pos, neg = S1 & (kind == "차별"), M1 & (kind == "정상")
    rep = {"시험 절반만": HALF, "쓰는 문장": len(keep), "학습과 겹쳐 뺌": dup, "차별(싱글턴)": int(pos.sum()), "정상(멀티턴 중립)": int(neg.sum()), "모델": {}}
    ref_p = cache.get("classifier_v7mix")
    for name, folder, t in MODELS:
        p = np.mean([cache[f] for f in folder.split("+")], axis=0)
        hit = p >= t
        sel = pos | neg
        y = pos[sel]

        def r_(mask):
            return rate([bool(x) for x in hit[mask]])
        m = {"기준값": t, "AP": float(average_precision_score(y, p[sel])), "AUC": float(roc_auc_score(y, p[sel])),
             "찾음": r_(pos), "명시적 찾음": r_(pos & (ei == "E")), "암시적 찾음": r_(pos & (ei == "I")),
             "정상 오탐": r_(neg), "암시적 AP": float(average_precision_score(pos[pos & (ei == "I") | neg], p[pos & (ei == "I") | neg])),
             "주제별 찾음": {g: r_(pos & np.array([g in r["groups"] for r in keep])) for g in GROUP.values()},
             # 작동점을 맞춘 비교(분석용): 섞음 기준값의 정상 오탐과 같은 오탐에서 몇 %를 찾나
             "섞음 오탐에 맞춘 찾음": rate([bool(x) for x in p[pos] >= np.quantile(p[neg], 1 - float(np.mean(ref_p[neg] >= 0.75)))])
             if ref_p is not None else None,
             "다른 문제(싱글턴) 잡음": r_(S1 & (kind == "다른 문제")),
             "멀티턴 차별 찾음(참고)": r_(M1 & (kind == "차별"))}
        rep["모델"][name] = m
        print(f"== {name} (기준값 {t})  AP {m['AP']:.3f} AUC {m['AUC']:.3f} 암시적 AP {m['암시적 AP']:.3f} | 찾음 {show(m['찾음'])}"
              f"  명시 {show(m['명시적 찾음'])}  암시 {show(m['암시적 찾음'])} | 정상 오탐 {show(m['정상 오탐'])}")
        print("     주제별:", ", ".join(f"{g} {v['개수']}/{v['전체']}" for g, v in m["주제별 찾음"].items() if v["전체"]))
        print(f"     섞음 오탐에 맞춘 찾음 {show(m['섞음 오탐에 맞춘 찾음'])}  다른 문제 잡음 {show(m['다른 문제(싱글턴) 잡음'])}  멀티턴 차별(참고) {show(m['멀티턴 차별 찾음(참고)'])}")
    name = "ethicsai_half.json" if HALF else "ethicsai.json"
    (out / name).write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print("→ outputs/disc_eval/" + name)


if __name__ == "__main__":
    main()
