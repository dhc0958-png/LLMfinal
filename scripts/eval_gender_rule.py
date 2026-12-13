"""성별 비하어 규칙(cushion/gender_rule.py)을 분류기에 더했을 때 실제 데이터에서 얼마나 더 잡고 얼마나 잘못 잡는지 잰다.

  python scripts/eval_gender_rule.py classifier_v7mix 0.75

분류기 점수는 eval_disc.py 가 저장한 outputs/disc_eval/<모델>_scores.npz 를 다시 쓰고, K-MHaS 시험만 새로 점수를 낸다.
주의: 사전 후보를 뽑을 때 UnSmile(train+valid)·KOLD·K-MHaS(train+valid)·KoMulti(train)을 봤다
      → 규칙이 한 번도 안 본 시험은 KoMulti test, K-MHaS test, HateScore, APEACH, 합성 민원.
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

from cushion import config, jsonl  # noqa: E402
from cushion.gender_rule import is_gender_hate  # noqa: E402

D = config.classifier_labels().index("DISCRIMINATION")
DATA = config.DATA_DIR
name, th = sys.argv[1], float(sys.argv[2])
z = np.load(ROOT / "outputs" / "disc_eval" / f"{name}_scores.npz")


def show(title: str, texts, model_hit, want=None) -> None:
    rule = np.array([is_gender_hate(str(t)) for t in texts])
    both = model_hit | rule
    if want is None:
        print(f"  {title:<28} 문장 {len(texts):>6,}  분류기 {model_hit.mean():6.1%}  분류기+규칙 {both.mean():6.1%}  (규칙만 잡은 것 {int((rule & ~model_hit).sum())})")
    else:
        print(f"  {title:<28} 문장 {len(texts):>6,}  분류기 {model_hit.mean():6.1%}  분류기+규칙 {both.mean():6.1%}  "
              f"(규칙이 더 잡은 것 {int((rule & ~model_hit).sum())})")


print(f"== {name} 기준값 {th}")
print("[찾아야 할 것: 재현율]")
km = pd.read_parquet(DATA / "raw/komultitext/test-00000-of-00001.parquet")
k = z["KoMulti"][:, D] >= th
g = (km.gender == 1).values
show("KoMulti test 성별 혐오", km.comment[g].tolist(), k[g], True)
from cushion.train_classifier import Classifier  # noqa: E402
c = Classifier(ROOT / "outputs" / name)
kt = pd.read_csv(DATA / "raw/kmhas/data/kmhas_test.txt", sep="\t")
lab = kt.label.astype(str).str.split(",")
gm = lab.apply(lambda x: "5" in x).values
nh = lab.apply(lambda x: x == ["8"]).values
sub = kt[gm | nh].document.astype(str).tolist()
sc = np.array([s["DISCRIMINATION"] for i in range(0, len(sub), 64) for s in c.scores(sub[i:i + 64])]) >= th
sel = (gm | nh)
gm2, nh2 = gm[sel], nh[sel]
show("K-MHaS test 성차별", [t for t, f in zip(sub, gm2) if f], sc[gm2], True)
us = pd.read_csv(DATA / "raw/unsmile/unsmile_valid_v1.0.tsv", sep="\t", quoting=csv.QUOTE_NONE)
u = z["UnSmile"][:, D] >= th
for col in ("여성/가족", "남성"):
    m = (us[col] == 1).values
    show(f"UnSmile valid {col} (사전 볼 때 봄)", us["문장"][m].tolist(), u[m], True)
gt = list(jsonl.read(DATA / "gender" / "classifier_test.jsonl")) if (DATA / "gender" / "classifier_test.jsonl").exists() else []
p = None
if gt:
    p = z["성별 사전 시험"][:, D] >= th if "성별 사전 시험" in z.files else None
    if p is not None:
        y = np.array([r["labels"][D] for r in gt]).astype(bool)
        show("성별 사전 시험 양성(만든 문장)", [r["text"] for r, f in zip(gt, y) if f], p[y], True)
print("[잘못 잡으면 안 되는 것: 정상 오탐]")
show("K-MHaS test 해당없음", [t for t, f in zip(sub, nh2) if f], sc[nh2])
z0 = ((km[["gender", "politics", "nation", "race", "region", "generation", "social_hierarchy", "appearance", "others",
           "profanity"]].sum(axis=1)) == 0).values
show("KoMulti test 라벨 0", km.comment[z0].tolist(), k[z0])
show("UnSmile valid clean", us["문장"][(us.clean == 1).values].tolist(), u[(us.clean == 1).values])
old = list(jsonl.read(DATA / "public" / "classifier_test.jsonl"))
ap = [r["text"] for r in old if r["source"] == "apeach" and not any(r["labels"])]
show("APEACH 정상", ap, z["APEACH 정상"][:, D] >= th)
hs = pd.read_csv(DATA / "raw/hatescore/HateScore.csv")
hc = hs[hs.macrolabel == "Clean"]
hc = pd.concat([hc[hc.source == s].sample(min(700, (hc.source == s).sum()), random_state=0) for s in hc.source.unique()])
show("HateScore 중립", hc.comment.tolist(), z["HateScore"][:, D] >= th)
syn = list(jsonl.read(DATA / "train" / "classifier_test.jsonl"))
cl = [k2 for k2, r in enumerate(syn) if not any(r["labels"])]
show("합성 민원 시험 정상", [syn[k2]["text"] for k2 in cl], z["합성 민원 시험"][cl, D] >= th)
if gt and p is not None:
    n = ~y
    show("성별 사전 시험 중립·인용(만든 문장)", [r["text"] for r, f in zip(gt, n) if f], p[n])
