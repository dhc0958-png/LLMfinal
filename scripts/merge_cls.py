"""두 분류기의 가중치를 평균한 모델을 만들고, 검증 문장 점수로 기준값을 고른다 (재학습 없음).

  python scripts/merge_cls.py merge classifier_v5 classifier_v7 classifier_v7mix 0.5
  python scripts/merge_cls.py thresholds classifier_v7mix     # eval_disc.py 로 만든 점수에서 기준값을 골라 저장

기준값 규칙(시험 결과를 보기 전에 정함): 차별·성희롱은 검증 문장 네 묶음(기존 공개, 새 공개, AI Hub, 합성 문장)을 합쳐 F1 최대,
나머지 라벨은 v5 와 같게 합성 문장 검증 자료에서 F1 최대(정답 8개 미만이면 네 묶음 합쳐서).
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
from cushion import config  # noqa: E402
from cushion.train_classifier import best_thresholds  # noqa: E402

OUT = ROOT / "outputs"
NAMES = config.classifier_labels()
VALID = ["valid 기존 공개", "valid 새 공개", "valid AI Hub", "valid 합성 문장"]


def merge(a: str, b: str, new: str, w: float) -> None:
    from safetensors.torch import load_file, save_file
    x, y = load_file(OUT / a / "model.safetensors"), load_file(OUT / b / "model.safetensors")
    if x.keys() != y.keys() or any(x[k].shape != y[k].shape for k in x):
        raise SystemExit("두 모델의 구조가 다릅니다.")
    dst = OUT / new
    dst.mkdir(parents=True, exist_ok=True)
    z = {k: ((1 - w) * x[k].float() + w * y[k].float()) if x[k].is_floating_point() else x[k] for k in x}
    save_file({k: v.contiguous() for k, v in z.items()}, dst / "model.safetensors", metadata={"format": "pt"})
    for p in (OUT / b).iterdir():
        if p.suffix in (".json", ".txt") and p.name not in ("thresholds.json", "metrics.json"):
            shutil.copy(p, dst / p.name)
    shutil.copy(OUT / a / "thresholds.json", dst / "thresholds.json")  # 기준값을 고르기 전 임시
    (dst / "merge.json").write_text(json.dumps({"a": a, "b": b, "w_b": w}), encoding="utf-8")
    print("저장", dst)


def thresholds(name: str) -> None:
    z = np.load(OUT / "disc_eval" / f"{name}_scores.npz")
    get = lambda gs: [np.concatenate([z[g + s] for g in gs]).tolist() for s in ("", "|y", "|m")]  # noqa: E731
    P, Y, M = get(VALID)
    p, y, m = get(VALID[3:])
    pooled, sent = best_thresholds(P, Y, M, NAMES), best_thresholds(p, y, m, NAMES)
    th = {}
    for i, n in enumerate(NAMES):
        few = sum(1 for k in range(len(y)) if m[k][i] and y[k][i]) < 8
        th[n] = pooled[n] if few or n in ("DISCRIMINATION", "SEXUAL") else sent[n]
    (OUT / name / "thresholds.json").write_text(json.dumps(th, indent=1), encoding="utf-8")
    print(th)


if __name__ == "__main__":
    if sys.argv[1] == "merge":
        merge(*sys.argv[2:5], float(sys.argv[5]))
    else:
        thresholds(sys.argv[2])
