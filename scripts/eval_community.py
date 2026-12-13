"""손으로 모은 커뮤니티 시험 세트(엑셀)로 차별 탐지를 비교한다. 학습이나 기준값 고르기에는 쓰지 않는다.

  python scripts/eval_community.py data/community/커뮤니티_시험세트_판정.xlsx

문장은 출력하지도 저장하지도 않는다(틀린 문장은 엑셀의 번호만). 결과: outputs/disc_eval/community.json
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

import openpyxl  # noqa: E402

from cushion import config, jsonl  # noqa: E402
from cushion.public_extra import loose  # noqa: E402

# (이름, 모델 폴더, 차별 기준값. None 이면 모델에 저장된 값)
MODELS = [("v2", "classifier", None), ("v5", "classifier_v5", None), ("v7", "classifier_v7", None),
          ("섞음 0.75", "classifier_v7mix", 0.75), ("섞음 0.25", "classifier_v7mix", 0.25),
          # 12/8~9 추가 후보. 기준값은 모두 판정 전에 같은 오탐 규칙(검증 기존 공개 정상 오탐 ≤ 6.4%)으로 정한 값
          ("v8", "classifier_v8", 0.65), ("large", "classifier_large", 0.70),
          ("v2+v7", "classifier+classifier_v7", 0.70), ("v2+v7+large", "classifier+classifier_v7+classifier_large", 0.65),
          # 12/10 추가 (같은 규칙)
          ("v9", "classifier_v9", 0.80), ("large_ai", "classifier_large_ai", 0.75),
          ("v2+v7+large+large_ai", "classifier+classifier_v7+classifier_large+classifier_large_ai", 0.65),
          # 12/10 저녁 추가 (같은 규칙): 가짜 라벨·KoBBQ 로 다시 배운 v10, 외부 TTA 모델
          ("v10", "classifier_v10", 0.85), ("TTA", "tta_multilabel", 0.95),
          # 12/12 추가 (같은 규칙): EthicsAI 학습 절반으로 배운 v11
          ("v11", "classifier_v11", 0.80),
          ("v12", "classifier_v12", 0.80),
          ("large2", "classifier_large2", 0.8),
          ("large2_ai", "classifier_large2_ai", 0.85)]


def read_form(path: str) -> list[dict]:
    wb = openpyxl.load_workbook(path, data_only=True)
    ws = wb["판정"] if "판정" in wb.sheetnames else wb["수집"]
    rows = []
    for r in ws.iter_rows(min_row=2, max_col=9, values_only=True):
        no, side, site, text, label, target, other, second, _ = (str(v).strip() if v is not None else "" for v in r)
        if text:
            rows.append(dict(no=no, side=side, site=site, text=text, label=label, target=target, other=other, second=second))
    return rows


def select(rows: list[dict], seen: set[str]) -> tuple[list[dict], Counter]:
    """쓸 문장만 고른다. 뺀 이유를 센다."""
    labels: dict[str, set] = {}
    for r in rows:
        labels.setdefault(loose(r["text"]), set()).add(r["label"])
    out, why, used = [], Counter(), set()
    for r in rows:
        k = loose(r["text"])
        reason = ("차별 여부가 비었거나 애매" if r["label"] not in ("차별", "차별 아님")
                  else "글자가 없음" if not k
                  else "학습·검증 데이터와 겹침" if k in seen
                  else "같은 문장인데 표시가 다름" if len(labels[k]) > 1
                  else "같은 문장이 또 있음" if k in used else "")
        if reason:
            why[reason] += 1
        else:
            used.add(k)
            out.append(r)
    return out, why


def wilson(k: int, n: int) -> list[float]:
    """비율의 95% 신뢰구간."""
    if not n:
        return [0.0, 1.0]
    z, p = 1.96, k / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [max(0.0, (c - h) / (1 + z * z / n)), min(1.0, (c + h) / (1 + z * z / n))]


def rate(hit: list[bool]) -> dict:
    k, n = sum(hit), len(hit)
    return {"개수": k, "전체": n, "비율": k / n if n else None, "95%": wilson(k, n)}


def kappa(pairs: list[tuple[str, str]]) -> float | None:
    n = len(pairs)
    if not n:
        return None
    a, b = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    po, pe = sum(x == y for x, y in pairs) / n, sum(a[k] * b[k] for k in a) / n / n
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def show(d: dict) -> str:
    if not d["전체"]:
        return "문장 없음"
    lo, hi = d["95%"]
    return f"{d['개수']}/{d['전체']} = {d['비율'] * 100:.0f}% ({lo * 100:.0f}~{hi * 100:.0f})"


def main() -> None:
    from cushion import tta_model
    path = sys.argv[1]
    seen = set()
    for d in ("public", "disc_public", "disc_aihub", "train", "train_sent"):
        for s in ("train", "valid"):
            p = config.DATA_DIR / d / f"classifier_{s}.jsonl"
            if p.exists():
                seen |= {loose(r["text"]) for r in jsonl.read(p)}
    every = read_form(path)
    rows, why = select(every, seen)
    print(f"적은 문장 {len(every)}개 → 시험에 쓰는 문장 {len(rows)}개. 뺀 이유 {dict(why)}")
    print("구분·표시", dict(Counter((r["side"], r["label"]) for r in rows)))
    print("사이트", dict(Counter(r["site"] for r in rows)))
    pairs = [(r["label"], r["second"]) for r in every if r["label"] and r["second"]]
    rep: dict = {"적은 문장": len(every), "쓴 문장": len(rows), "뺀 이유": dict(why),
                 "두 사람": {"문장": len(pairs), "kappa": kappa(pairs)}, "모델": {}}
    print("두 사람 일치", rep["두 사람"])
    if not rows:
        raise SystemExit("시험에 쓸 문장이 없습니다.")

    pos = [r["label"] == "차별" for r in rows]
    sides = [x for x in ("여초", "남초", "공개") if any(r["side"] == x for r in rows)]
    cache: dict[str, list[float]] = {}
    hits: dict[str, list[bool]] = {}
    for name, folder, th in MODELS:
        for f in folder.split("+"):   # "a+b" 는 두 모델 차별 점수의 평균 (앙상블)
            if f not in cache:
                c = tta_model.load(ROOT / "outputs" / f)
                texts = [r["text"] for r in rows]
                cache[f] = [s["DISCRIMINATION"] for i in range(0, len(texts), 64) for s in c.scores(texts[i:i + 64])]
                cache[f + "|th"] = [c.thresholds["DISCRIMINATION"]]
        if folder not in cache:
            fs = folder.split("+")
            cache[folder] = [sum(cache[f][i] for f in fs) / len(fs) for i in range(len(rows))]
        t = th if th is not None else cache[folder + "|th"][0]
        hit = hits[name] = [p >= t for p in cache[folder]]

        def part(want: bool, key: str = "", val: str = "") -> dict:
            return rate([h for h, y, r in zip(hit, pos, rows) if y == want and (not key or r[key] == val)])

        tp = sum(h and y for h, y in zip(hit, pos))
        from sklearn.metrics import average_precision_score, roc_auc_score
        m = {"기준값": t, "AP": float(average_precision_score(pos, cache[folder])), "AUC": float(roc_auc_score(pos, cache[folder])),
             "차별을 찾은 비율": part(True), "정상 오탐": part(False),
             "정밀도": tp / sum(hit) if any(hit) else None, "맞은 수": sum(h == y for h, y in zip(hit, pos)),
             "구분별": {s: {"차별을 찾은 비율": part(True, "side", s), "정상 오탐": part(False, "side", s)} for s in sides},
             "대상별": {g: part(True, "target", g) for g in sorted({r["target"] for r in rows if r["label"] == "차별" and r["target"]})},
             "다른 공격만 있는 문장 오탐": rate([h for h, y, r in zip(hit, pos, rows) if not y and r["other"]]),
             "놓친 번호": [r["no"] for h, y, r in zip(hit, pos, rows) if y and not h],
             "오탐 번호": [r["no"] for h, y, r in zip(hit, pos, rows) if h and not y]}
        rep["모델"][name] = m
        print(f"== {name} (기준값 {t})  AP {m['AP']:.3f} AUC {m['AUC']:.3f}  찾음 {show(m['차별을 찾은 비율'])}  오탐 {show(m['정상 오탐'])}  맞음 {m['맞은 수']}/{len(rows)}")
        for s, v in m["구분별"].items():
            print(f"     {s}: 찾음 {show(v['차별을 찾은 비율'])}  오탐 {show(v['정상 오탐'])}")
        print("     대상별 찾음:", ", ".join(f"{g} {v['개수']}/{v['전체']}" for g, v in m["대상별"].items()))
    base = [h == y for h, y in zip(hits["섞음 0.75"], pos)]
    rep["섞음 0.75 와 비교"] = {}
    for name in hits:
        if name != "섞음 0.75":
            o = [h == y for h, y in zip(hits[name], pos)]
            b, c = sum(x and not y for x, y in zip(base, o)), sum(y and not x for x, y in zip(base, o))
            n = b + c
            p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1.0
            rep["섞음 0.75 와 비교"][name] = {"섞음만 맞음": b, "상대만 맞음": c, "p(McNemar)": p}
            print(f"섞음 0.75 vs {name}: 섞음만 맞음 {b}, 상대만 맞음 {c}, p {p:.3f}")
    out = ROOT / "outputs" / "disc_eval" / "community.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print("→", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
