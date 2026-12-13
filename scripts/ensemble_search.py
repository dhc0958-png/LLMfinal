"""여러 분류기 점수를 평균하는 앙상블을 검증 문장으로만 고르고, 고른 뒤에 시험 점수를 본다 (학습 없음).

  python scripts/ensemble_search.py classifier classifier_v5 classifier_v7 classifier_v7mix classifier_v8

점수는 eval_disc.py 가 저장한 outputs/disc_eval/<모델>_scores.npz (모델마다 같은 문장).
고르는 규칙(시험을 보기 전에 정함):
  1) 조합: 검증 세 묶음(기존 공개·새 공개·AI Hub)을 합친 차별 AP 가 가장 높은 것
  2) 기준값: 검증 기존 공개 정상 1,673개의 차별 오탐이 6.4%(v2 값) 이하인 가장 낮은 값 (v7mix 와 같은 규칙)
결과: outputs/disc_eval/ensemble.json
"""
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
from cushion import config  # noqa: E402

D = config.classifier_labels().index("DISCRIMINATION")
DATA, OUT = config.DATA_DIR, ROOT / "outputs" / "disc_eval"
VALID = ["valid 기존 공개", "valid 새 공개", "valid AI Hub"]
TEST = ["기존 공개 시험(6천 표본)", "AI Hub 71833 시험", "KoSBi 시험(2천 표본)", "AI Hub 558 시험"]
MACRO = "--macro" in sys.argv     # 검증 세 묶음 AP 를 따로 재서 평균 (묶음 크기에 덜 휘둘림)
names = [a for a in sys.argv[1:] if not a.startswith("--")]
Z = {n: np.load(OUT / f"{n}_scores.npz") for n in names}
ref = Z[names[0]]
# AI Hub 데이터 없이 잰 점수(eval_disc.py 가 AI Hub 묶음을 건너뜀)면 그 묶음은 빼고 계산한다
VALID = [g for g in VALID if g + "|y" in ref.files]
TEST = [g for g in TEST if g + "|y" in ref.files]
for n in names[1:]:   # 같은 문장·같은 정답인지 확인
    for g in VALID + TEST:
        assert np.array_equal(Z[n][g + "|y"], ref[g + "|y"]), (n, g)


def score(combo, key):
    return np.mean([Z[n][key][:, D] for n in combo], axis=0)


def ap_of(combo, groups):
    p = np.concatenate([score(combo, g) for g in groups])
    y = np.concatenate([ref[g + "|y"][:, D] for g in groups])
    m = np.concatenate([ref[g + "|m"][:, D] for g in groups]) == 1
    return average_precision_score(y[m], p[m])


def rule_th(combo):
    p, y, m = score(combo, "valid 기존 공개"), ref["valid 기존 공개|y"], ref["valid 기존 공개|m"]
    cl = (y.sum(1) == 0) & (m[:, D] == 1)
    for t in np.round(np.arange(0.05, 1.0, 0.05), 2):
        if (p[cl] >= t).mean() <= 0.064:
            return float(t)
    return 0.95


us = pd.read_csv(DATA / "raw/unsmile/unsmile_valid_v1.0.tsv", sep="\t", quoting=csv.QUOTE_NONE)
km = pd.read_parquet(DATA / "raw/komultitext/test-00000-of-00001.parquet")
KM = ["gender", "nation", "race", "region", "generation", "social_hierarchy", "appearance"]


def test_report(combo, t):
    r = {"기준값": t}
    for g in TEST:
        r[g + " AP"] = round(ap_of(combo, [g]), 3)
    u = score(combo, "UnSmile")
    r["UnSmile AP"] = round(average_precision_score(1 - us.clean.values, u), 3)
    r["UnSmile 재현율"] = round(float((u[us.clean.values == 0] >= t).mean()), 3)
    r["UnSmile 여성/남성"] = [round(float((u[us[c].values == 1] >= t).mean()), 3) for c in ("여성/가족", "남성")]
    r["UnSmile 정상 오탐"] = round(float((u[us.clean.values == 1] >= t).mean()), 3)
    k = score(combo, "KoMulti")
    y = (km[KM].sum(axis=1) > 0).values
    r["KoMulti AP"] = round(average_precision_score(y, k), 3)
    hit = k >= t
    r["KoMulti P/R"] = [round(float((hit & y).sum() / max(1, hit.sum())), 3), round(float((hit & y).sum() / y.sum()), 3)]
    r["KoMulti 성별 재현율"] = round(float(hit[km.gender.values == 1].mean()), 3)
    r["APEACH 정상 오탐"] = round(float((score(combo, "APEACH 정상") >= t).mean()), 3)
    r["HateScore 중립 오탐"] = round(float((score(combo, "HateScore") >= t).mean()), 3)
    return r


rows = []
for k in range(1, len(names) + 1):
    for combo in itertools.combinations(names, k):
        rows.append((np.mean([ap_of(combo, [g]) for g in VALID]) if MACRO else ap_of(combo, VALID), combo))
rows.sort(reverse=True)
print("검증 AP 상위 10개 조합", "(세 묶음 평균)" if MACRO else "(세 묶음 합침)")
for a, c in rows[:10]:
    print(f"  {a:.4f}  {' + '.join(c)}")
print("모델 하나씩:", {c[0]: round(a, 4) for a, c in rows if len(c) == 1})
best = rows[0][1]
rep = {"고른 조합": best, "검증 AP": rows[0][0], "모델별": {}}
for c in [(n,) for n in names] + [best]:
    t = rule_th(c)
    rep["모델별"][" + ".join(c)] = test_report(c, t)
    print("==", " + ".join(c), test_report(c, t))
(OUT / ("ensemble_macro.json" if MACRO else "ensemble.json")).write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
