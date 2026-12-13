"""차별 라벨 오류 모으기 (공개 데이터만). eval_disc 가 저장한 점수(npz)를 쓰고, 같은 표본을 다시 뽑아 문장과 맞춘다.

  python scripts/error_dump.py classifier_v7mix 0.75   → outputs/error_analysis/<이름>_*.jsonl (깃 제외)

AI Hub 묶음은 문장을 꺼내지 않는다. 출력은 개수·출처별 비율만, 문장은 파일로만.
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

import numpy as np  # noqa: E402

from cushion import config, jsonl  # noqa: E402

NAMES = config.classifier_labels()
D = NAMES.index("DISCRIMINATION")
DATA, OUT = config.DATA_DIR, ROOT / "outputs" / "error_analysis"


def read(d: str, split: str = "test") -> list[dict]:
    return list(jsonl.read(DATA / d / f"classifier_{split}.jsonl"))


def groups() -> dict[str, list[dict]]:
    """eval_disc.main 과 같은 순서로 같은 표본을 뽑는다 (AI Hub 는 순서만 맞추고 버림)."""
    rng = random.Random(0)
    old = read("public")
    apeach_clean = [r for r in old if r["source"] == "apeach" and not any(r["labels"])]
    pub = read("disc_public")
    g = {"기존 공개 시험(6천 표본)": rng.sample(old, 6000)}
    g["KoSBi 시험(2천 표본)"] = rng.sample([r for r in pub if r["source"] == "kosbi"], 2000)
    g["APEACH 정상"] = apeach_clean
    g["valid 기존 공개"] = rng.sample(read("public", "valid"), 4000)
    g["valid 새 공개"] = rng.sample(read("disc_public", "valid"), 3000)
    return g


def main() -> None:
    name, th = sys.argv[1], float(sys.argv[2])
    z = np.load(ROOT / "outputs" / "disc_eval" / f"{name}_scores.npz")
    OUT.mkdir(parents=True, exist_ok=True)
    for g, rows in groups().items():
        p, y, m = z[g][:, D], z[g + "|y"][:, D], z[g + "|m"][:, D]
        assert len(rows) == len(p) and all(int(r["labels"][D]) == int(v) for r, v in zip(rows, y)), g
        fp = [dict(r, score=float(s)) for r, s, t, k in zip(rows, p, y, m) if k and not t and s >= th]
        fn = [dict(r, score=float(s)) for r, s, t, k in zip(rows, p, y, m) if k and t and s < th]
        tag = g.split("(")[0].strip().replace(" ", "_")
        for kind, xs in (("fp", fp), ("fn", fn)):
            jsonl.write(OUT / f"{name}_{tag}_{kind}.jsonl", sorted(xs, key=lambda r: -r["score"] if kind == "fp" else r["score"]))
        n_neg, n_pos = int(((y == 0) & (m == 1)).sum()), int(((y == 1) & (m == 1)).sum())
        print(f"{g}: 오탐 {len(fp)}/{n_neg}  놓침 {len(fn)}/{n_pos}  "
              f"오탐 출처 {dict(Counter(r['source'] for r in fp).most_common(6))}  "
              f"놓침 출처 {dict(Counter(r['source'] for r in fn).most_common(6))}")


if __name__ == "__main__":
    main()
