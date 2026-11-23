"""끼워 넣을 유해 문구 늘리기 ③ 합성 민원의 유해 문구를 새 문구 풀로 바꿔 학습 데이터 v3 만들기 (CPU, 몇 초)

  python scripts/reinject.py [--p-new 0.6]

- train·valid 민원만 바꾼다. test 668건은 그대로 두어 이전 모델과 같은 시험지로 비교한다.
- 같은 민원·같은 위치에서 문구만 바꾸므로 정화 정답(clean_text)·요구사항·라벨은 그대로다.
- 원래 v2 는 data/synth/toxic_v2.jsonl 로 보관하고, data/synth/toxic.jsonl 과 data/train/*.jsonl 을 v3 로 덮어쓴다.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cushion import config, jsonl  # noqa: E402
from cushion.dataset import check, export, split_of  # noqa: E402

SYNTH = ROOT / "data" / "synth" / "toxic.jsonl"
V2 = ROOT / "data" / "synth" / "toxic_v2.jsonl"
POOL = ROOT / "data" / "phrases" / "pool.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--p-new", type=float, default=0.6, help="문구 하나를 새 문구로 바꿀 확률 (나머지는 기존 템플릿 유지)")
    ap.add_argument("--pool", default=str(POOL), help="문구 풀 (v4: data/phrases/pool_v4.json)")
    ap.add_argument("--tag", default="v3", help="난수 씨앗·출력 이름 (v3 | v4)")
    ap.add_argument("--p-fresh", type=float, default=0.0,
                    help="v4: 바꿀 때 source 가 claude:v4 인 새 유형 문구를 먼저 고를 확률 (수가 적어 묻히지 않게)")
    a = ap.parse_args()
    if not V2.exists():
        shutil.copy2(SYNTH, V2)
    pool = {l: ps for l, ps in json.loads(Path(a.pool).read_text(encoding="utf-8")).items() if ps}
    cfg = config.synth()["split"]
    rows = list(jsonl.read(V2))
    out, n_rep, n_span = [], Counter(), Counter()
    for r in rows:
        if split_of(r["seed_id"], cfg["valid"], cfg["test"]) == "test":
            out.append(r)
            continue
        rng = random.Random(f"{a.tag}:{r['id']}")
        text, spans, shift = r["text"], [], 0
        for sp in sorted(r["spans"], key=lambda s: s["start"]):
            a_, b_ = sp["start"] + shift, sp["end"] + shift
            if sp["label"] in pool:
                n_span[sp["label"]] += 1
            group = config.domain_group(r["domain"])   # admin | school: 학교 문구는 학교 민원에만
            fits = [p["text"] for p in pool.get(sp["label"], []) if p.get("ctx", "any") in ("any", group)]
            fresh = [p["text"] for p in pool.get(sp["label"], []) if p.get("source") == "claude:v4"
                     and p.get("ctx", "any") in ("any", group)]
            if fits and rng.random() < a.p_new:
                new = rng.choice(fresh) if fresh and rng.random() < a.p_fresh else rng.choice(fits)
                text = text[:a_] + new + text[b_:]
                shift += len(new) - (b_ - a_)
                spans.append({**sp, "start": a_, "end": a_ + len(new), "text": new, "source": f"pool:{sp['label']}"})
                n_rep[sp["label"]] += 1
            else:
                spans.append({**sp, "start": a_, "end": b_})
        out.append({**r, "text": text, "spans": spans})
    errs = check(out)
    if errs:
        raise SystemExit(f"검사 실패 {len(errs)}건: {errs[:3]}")
    jsonl.write(SYNTH, out)
    counts = export(out, ROOT / "data" / "train")
    print(f"{a.tag}: 민원 {len(out)}건, 바꾼 문구 {sum(n_rep.values())}/{sum(n_span.values())} (train·valid)")
    print("  라벨별:", ", ".join(f"{l} {n_rep[l]}/{n_span[l]}" for l in n_span))
    print("  내보낸 파일:", counts)
    ex = next(r for r in out if any(s["source"].startswith("pool:") for s in r["spans"]))
    print("  예:", ex["text"][:200])


if __name__ == "__main__":
    main()
