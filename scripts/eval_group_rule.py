"""집단 비하어 규칙(cushion/group_rule.py, 성별 밖)을 분류기에 더하면 얼마나 더 잡고 얼마나 잘못 잡는지 잰다.

  python scripts/eval_group_rule.py classifier_v7mix 0.75

사전 후보는 UnSmile train·KoMulti train·K-MHaS train 에서만 뽑았다 → 아래 시험은 모두 사전이 안 본 문장.
분류기 점수는 eval_disc.py 가 저장한 outputs/disc_eval/<모델>_scores.npz 를 쓰고, K-MHaS 시험만 새로 점수를 낸다.
문장은 출력하지 않는다(개수만).
"""
import csv
import os
import sys
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cushion import config, jsonl, tta_model  # noqa: E402
from cushion.group_rule import hits  # noqa: E402

D = config.classifier_labels().index("DISCRIMINATION")
DATA = config.DATA_DIR
name, th = sys.argv[1], float(sys.argv[2])
z = np.load(ROOT / "outputs" / "disc_eval" / f"{name}_scores.npz")
tot = {"더 잡음": 0, "잘못 더 잡음": 0}


def show(title, texts, model_hit, positive: bool) -> None:
    hs = [hits(str(t)) for t in texts]
    rule = np.array([bool(h) for h in hs])
    extra = rule & ~model_hit
    by = {}
    for h, e in zip(hs, extra):
        if e:
            for g in h:
                by[g] = by.get(g, 0) + 1
    tot["더 잡음" if positive else "잘못 더 잡음"] += int(extra.sum())
    print(f"  {title:<26} 문장 {len(texts):>6,}  분류기 {model_hit.mean():6.1%}  +규칙 {(model_hit | rule).mean():6.1%}  "
          f"(규칙이 {'더 잡은' if positive else '잘못 더 잡은'} 것 {int(extra.sum())} {by})")


print(f"== {name} 기준값 {th}")
print("[찾아야 할 것]")
km = pd.read_parquet(DATA / "raw/komultitext/test-00000-of-00001.parquet")
k = z["KoMulti"][:, D] >= th
for col in ("nation", "race", "region", "generation", "appearance", "social_hierarchy"):
    m = (km[col] == 1).values
    show(f"KoMulti test {col}", km.comment[m].tolist(), k[m], True)
us = pd.read_csv(DATA / "raw/unsmile/unsmile_valid_v1.0.tsv", sep="\t", quoting=csv.QUOTE_NONE)
u = z["UnSmile"][:, D] >= th
for col in ("인종/국적", "지역", "연령", "종교", "성소수자", "기타 혐오"):
    m = (us[col] == 1).values
    show(f"UnSmile valid {col}", us["문장"][m].tolist(), u[m], True)
c = tta_model.load(ROOT / "outputs" / name)
kt = pd.read_csv(DATA / "raw/kmhas/data/kmhas_test.txt", sep="\t")
lab = kt.label.astype(str).str.split(",")
codes = {"0": "출신", "1": "외모·장애", "4": "나이", "6": "인종", "7": "종교"}
want = lab.apply(lambda x: bool(set(x) & set(codes))).values
nh = lab.apply(lambda x: x == ["8"]).values
sel = want | nh
sub = kt.document[sel].astype(str).tolist()
sc = np.array([s["DISCRIMINATION"] for i in range(0, len(sub), 64) for s in c.scores(sub[i:i + 64])]) >= th
labs = lab[sel].tolist()
for code, g in codes.items():
    m = np.array([code in x for x in labs])
    show(f"K-MHaS test {g}", [t for t, f in zip(sub, m) if f], sc[m], True)
print("[잘못 잡으면 안 되는 것]")
m = np.array([x == ["8"] for x in labs])
show("K-MHaS test 해당없음", [t for t, f in zip(sub, m) if f], sc[m], False)
z0 = (km[["gender", "politics", "nation", "race", "region", "generation", "social_hierarchy", "appearance", "others",
          "profanity"]].sum(axis=1) == 0).values
show("KoMulti test 라벨 0", km.comment[z0].tolist(), k[z0], False)
show("UnSmile valid clean", us["문장"][(us.clean == 1).values].tolist(), u[(us.clean == 1).values], False)
old = list(jsonl.read(DATA / "public" / "classifier_test.jsonl"))
show("APEACH 정상", [r["text"] for r in old if r["source"] == "apeach" and not any(r["labels"])], z["APEACH 정상"][:, D] >= th, False)
hs = pd.read_csv(DATA / "raw/hatescore/HateScore.csv")
hc = hs[hs.macrolabel == "Clean"]
hc = pd.concat([hc[hc.source == s].sample(min(700, (hc.source == s).sum()), random_state=0) for s in hc.source.unique()])
show("HateScore 중립", hc.comment.tolist(), z["HateScore"][:, D] >= th, False)
syn = list(jsonl.read(DATA / "train" / "classifier_test.jsonl"))
cl = [i for i, r in enumerate(syn) if not any(r["labels"])]
show("합성 민원 시험 정상", [syn[i]["text"] for i in cl], z["합성 민원 시험"][cl, D] >= th, False)
print("합계", tot)
