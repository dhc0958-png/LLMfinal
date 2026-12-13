"""차별·혐오 추가 학습 전후 비교. 시험 문장은 모든 모델이 같은 것을 쓴다. 문장은 출력하지 않고 개수·비율만 낸다.

  python scripts/eval_disc.py classifier classifier_v5 classifier_v7   → outputs/disc_eval/<이름>.json
"""
from __future__ import annotations

import csv
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cushion import config, jsonl, tta_model  # noqa: E402
from cushion.train_classifier import Classifier, label_metrics  # noqa: E402

NAMES = config.classifier_labels()
D, S = NAMES.index("DISCRIMINATION"), NAMES.index("SEXUAL")
DATA, OUT = config.DATA_DIR, ROOT / "outputs" / "disc_eval"
UNSMILE = ["여성/가족", "남성", "성소수자", "인종/국적", "연령", "지역", "종교", "기타 혐오"]
KOMULTI = ["gender", "nation", "race", "region", "generation", "social_hierarchy", "appearance"]


def read(d: str, split: str = "test") -> list[dict]:
    return list(jsonl.read(DATA / d / f"classifier_{split}.jsonl"))


def main() -> None:
    rng = random.Random(0)
    old = read("public")
    apeach_sex = [r for r in old if r["source"] == "apeach" and r["labels"][S]]
    apeach_clean = [r for r in old if r["source"] == "apeach" and not any(r["labels"])]
    pub = read("disc_public")
    # AI Hub 는 저장소에 없다(약관상 제3자 제공 금지). 각자 받아 data/disc_aihub 를 만들었을 때만 잰다
    has_ai = (DATA / "disc_aihub" / "classifier_test.jsonl").exists()
    ai = read("disc_aihub") if has_ai else []
    groups = {
        "기존 공개 시험(6천 표본)": rng.sample(old, 6000),
        "합성 민원 시험": read("train"),
        "KoSBi 시험(2천 표본)": rng.sample([r for r in pub if r["source"] == "kosbi"], 2000),
        "APEACH 성희롱": apeach_sex,
        "APEACH 정상": apeach_clean,
        # 기준값을 고르는 데만 쓰는 valid
        "valid 기존 공개": rng.sample(read("public", "valid"), 4000),
        "valid 새 공개": rng.sample(read("disc_public", "valid"), 3000),
    }
    if has_ai:
        groups["AI Hub 558 시험"] = [r for r in ai if r["source"] == "aihub558"]
        groups["AI Hub 71833 시험"] = [r for r in ai if r["source"] == "aihub71833"]
        groups["valid AI Hub"] = rng.sample(read("disc_aihub", "valid"), 3000)
    groups["valid 합성 문장"] = read("train_sent", "valid")
    if (DATA / "gender" / "classifier_test.jsonl").exists():   # 성별 혐오 사전 시험(학습에 없는 비하어·문구 포함)
        groups["성별 사전 시험"] = read("gender")
    us = pd.read_csv(DATA / "raw/unsmile/unsmile_valid_v1.0.tsv", sep="\t", quoting=csv.QUOTE_NONE)
    km = pd.read_parquet(DATA / "raw/komultitext/test-00000-of-00001.parquet")
    hs = pd.read_csv(DATA / "raw/hatescore/HateScore.csv")
    hc = hs[hs.macrolabel == "Clean"]
    hc = pd.concat([hc[hc.source == s].sample(min(700, (hc.source == s).sum()), random_state=0)
                    for s in hc.source.unique()])
    OUT.mkdir(parents=True, exist_ok=True)

    for name in sys.argv[1:]:
        c, t0 = tta_model.load(ROOT / "outputs" / name), time.time()
        th = c.thresholds

        def score(texts) -> list[list[float]]:
            texts = [str(x) for x in texts]
            order = sorted(range(len(texts)), key=lambda k: len(texts[k]))
            res: list = [None] * len(texts)
            for i in range(0, len(order), 64):
                ks = order[i:i + 64]
                for k, s in zip(ks, c.scores([texts[k] for k in ks])):
                    res[k] = [s[n] for n in NAMES]
            return res

        def keep(key: str, texts) -> list[list[float]]:
            raw[key] = score(texts)
            return raw[key]

        rep: dict = {"thresholds": th}
        raw: dict = {}   # 점수만 저장(문장 없음): 기준값을 바꿔 다시 재기 위해
        for g, rows in groups.items():
            p = score(r["text"] for r in rows)
            raw[g], raw[g + "|y"], raw[g + "|m"] = p, [r["labels"] for r in rows], [r["mask"] for r in rows]
            m = label_metrics(p, [r["labels"] for r in rows], [r["mask"] for r in rows], NAMES, th)["all"]
            cl = [k for k, r in enumerate(rows) if not any(r["labels"]) and r["mask"][D]]
            rep[g] = {"n": len(rows), "macro_f1": m["_macro_f1"],
                      "labels": {k: v for k, v in m.items() if not k.startswith("_")},
                      "정상 수": len(cl),
                      "정상 차별 오탐": sum(p[k][D] >= th["DISCRIMINATION"] for k in cl) / max(1, len(cl)),
                      "정상 성희롱 오탐": sum(p[k][S] >= th["SEXUAL"] for k in cl) / max(1, len(cl))}
        hit = pd.Series([x[D] for x in keep("UnSmile", us["문장"])]) >= th["DISCRIMINATION"]
        rep["UnSmile 재현율"] = {g: [float(hit.values[us[g] == 1].mean()), int((us[g] == 1).sum())] for g in UNSMILE}
        rep["UnSmile 정상 오탐"] = float(hit.values[us.clean == 1].mean())
        hit = (pd.Series([x[D] for x in keep("KoMulti", km.comment)]) >= th["DISCRIMINATION"]).values
        y, z = (km[KOMULTI].sum(axis=1) > 0).values, (km[KOMULTI + ["politics", "others", "profanity"]].sum(axis=1) == 0).values
        tp = int((hit & y).sum())
        pr, rc = tp / max(1, hit.sum()), tp / y.sum()
        rep["KoMulti"] = {"P": float(pr), "R": float(rc), "F1": float(2 * pr * rc / (pr + rc)), "라벨 0 오탐": float(hit[z].mean()),
                          "재현율": {g: float(hit[(km[g] == 1).values].mean()) for g in KOMULTI}}
        hit = (pd.Series([x[D] for x in keep("HateScore", hc.comment)]) >= th["DISCRIMINATION"]).values
        rep["HateScore 중립 오탐"] = {s: float(hit[(hc.source == s).values].mean()) for s in hc.source.unique()}
        (OUT / f"{name}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
        np.savez_compressed(OUT / f"{name}_scores.npz", **{k: np.array(v, dtype=np.float32) for k, v in raw.items()})
        print(f"===== {name}  ({(time.time() - t0) / 60:.0f}분)")
        for g in groups:
            r = rep[g]
            f = {k: f"P {r['labels'][k]['precision']:.2f} R {r['labels'][k]['recall']:.2f} F1 {r['labels'][k]['f1']:.2f}"
                 for k in ("DISCRIMINATION", "SEXUAL") if k in r["labels"]}
            print(f"  {g:<18} macro {r['macro_f1']:.3f}  {f}  정상 오탐 차별 {r['정상 차별 오탐']:.3f} 성희롱 {r['정상 성희롱 오탐']:.3f}")
        for g in ("UnSmile 재현율", "UnSmile 정상 오탐", "KoMulti", "HateScore 중립 오탐"):
            print("  ", g, rep[g])


if __name__ == "__main__":
    main()
