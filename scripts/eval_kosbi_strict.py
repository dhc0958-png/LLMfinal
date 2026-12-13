"""KoSBi 시험을 '엄격' 정답으로 다시 잰다 (eval_disc 점수 재사용, 다시 추론하지 않음).

KoSBi unsafe 의 90% 는 세부 라벨이 undefined·고정관념이라 앞 문맥 없이 보면 중립 문장이 많다.
엄격: 편견(prejudice)·차별(discrimination) 세부 라벨만 양성, safe 는 정상, 나머지 unsafe 는 뺀다.

  python scripts/eval_kosbi_strict.py classifier:0.7 classifier_v7mix:0.75 classifier_large:0.7
  python scripts/eval_kosbi_strict.py classifier+classifier_v7:0.7     # 점수 평균 앙상블
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

import numpy as np  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

from cushion.public_extra import kosbi_strict, loose  # noqa: E402
from error_dump import D, groups  # noqa: E402

G = "KoSBi 시험(2천 표본)"


def main() -> None:
    keep = kosbi_strict()
    rows = groups()[G]
    strict = np.array([loose(r["text"]) in keep for r in rows])
    y = np.array([r["labels"][D] for r in rows])
    sel = (y == 0) | strict
    print(f"표본: 엄격 양성 {int((strict & (y == 1)).sum())}, 정상 {int((y == 0).sum())}, 뺀 약한 양성 {int(((y == 1) & ~strict).sum())}")
    for arg in sys.argv[1:]:
        name, t = arg.split(":")
        t = float(t)
        p = np.mean([np.load(ROOT / "outputs" / "disc_eval" / f"{n}_scores.npz")[G][:, D] for n in name.split("+")], axis=0)
        ys, ps = y[sel], p[sel]
        print(f"{name:22} AP 원래 {average_precision_score(y, p):.3f}  엄격 {average_precision_score(ys, ps):.3f}  "
              f"엄격 재현율 {(ps[ys == 1] >= t).mean():.2f}  약한 양성 잡음 {(p[(y == 1) & ~strict] >= t).mean():.2f}  "
              f"정상 오탐 {(ps[ys == 0] >= t).mean():.3f}")


if __name__ == "__main__":
    main()
