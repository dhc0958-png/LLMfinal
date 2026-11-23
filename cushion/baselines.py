"""비교 대상(베이스라인) 예측 만들기 → cushion.evaluate 로 채점.

  python -m cushion.baselines --system identity   # 아무것도 안 함 (하한선)
  python -m cushion.baselines --system rule       # 욕설 사전 단어가 든 문장을 통째로 삭제 (단순 필터)
  python -m cushion.baselines --system oracle     # 정답 그대로 (지표 점검용 상한선)
  python -m cushion.baselines --system claude     # 파인튜닝 없이 Claude에 지시만 (Claude API 비용 발생)

발표 메시지: "욕설 필터는 요구까지 지우고, 큰 모델은 비싸고 외부 전송 문제가 있다 → 작은 파인튜닝 모델".
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import config, jsonl
from .dataset import SFT_SYSTEM
from .evaluate import load_gold
from .llm import LLMTask, make_backend
from .textutil import insertion_points


def predict_identity(row: dict) -> dict:
    return {"id": row["id"], "cleaned": row["text"], "requirements": {}, "risk_labels": []}


def predict_rule(row: dict, words: list[str]) -> dict:
    text = row["text"]
    pts = insertion_points(text)
    kept, removed = [], False
    for a, b in zip(pts, pts[1:]):
        sent = text[a:b]
        if any(w in sent for w in words):
            removed = True
        else:
            kept.append(sent)
    return {"id": row["id"], "cleaned": "".join(kept).strip(), "requirements": {},
            "risk_labels": ["PROFANITY"] if removed else []}


def predict_oracle(row: dict) -> dict:
    return {"id": row["id"], "cleaned": row["clean_text"], "requirements": row["requirements"],
            "risk_labels": row["labels"]}


def output_schema() -> dict:
    req = {
        "type": "object",
        "properties": {
            "type": {"type": "string", "enum": config.request_types()},
            "target": {"type": "string"},
            "detail": {"type": "string"},
        },
        "required": ["type", "target", "detail"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "cleaned": {"type": "string"},
            "requirements": {
                "type": "object",
                "properties": {
                    "requests": {"type": "array", "items": req},
                    "facts": {"type": "array", "items": {"type": "string"}},
                    "deadline": {"type": "string"},
                    "location": {"type": "string"},
                },
                "required": ["requests", "facts", "deadline", "location"],
                "additionalProperties": False,
            },
            "risk_labels": {"type": "array", "items": {"type": "string", "enum": config.toxicity_labels()}},
            "intensity": {"type": "integer"},
        },
        "required": ["cleaned", "requirements", "risk_labels", "intensity"],
        "additionalProperties": False,
    }


def claude_tasks(rows: list[dict]) -> list[LLMTask]:
    labels = ", ".join(f"{t['id']}({t['name']})" for t in config.taxonomy()["toxicity"])
    system = (f"{SFT_SYSTEM}\n위험 유형(risk_labels)은 다음 중에서 고르세요: {labels}. "
              "강도(intensity)는 0 정중 / 1 정당한 분노 / 2 무례 / 3 욕설·모욕 / 4 협박·성희롱·스토킹.")
    schema = output_schema()
    return [LLMTask(custom_id=f"b-{r['id']}"[:64], kind="clean", system=system, user=r["text"], schema=schema,
                    effort=config.synth()["llm"]["tone_effort"], meta={"id": r["id"]}) for r in rows]


def main() -> None:
    ap = argparse.ArgumentParser(description="베이스라인 예측")
    ap.add_argument("--system", choices=["identity", "rule", "oracle", "claude"], required=True)
    ap.add_argument("--gold", default=config.DATA_DIR / "synth" / "toxic.jsonl")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    rows = load_gold(args.gold, args.split or None)
    out = Path(args.out or config.DATA_DIR / "preds" / f"{args.system}.jsonl")
    if args.system == "identity":
        preds = [predict_identity(r) for r in rows]
    elif args.system == "rule":
        words = list(config.lexicon("profanity")) + list(config.lexicon("intensifier")) + list(config.lexicon("insult"))
        preds = [predict_rule(r, words) for r in rows]
    elif args.system == "oracle":
        preds = [predict_oracle(r) for r in rows]
    else:
        backend = make_backend("anthropic", config.synth(), [], args.model)
        tasks = claude_tasks(rows)
        by_cid = {t.custom_id: t.meta["id"] for t in tasks}
        preds = []
        for res in backend.run(tasks, workers=args.workers):
            rid = by_cid[res.custom_id]
            preds.append({"id": rid, "output": json.dumps(res.data, ensure_ascii=False) if res.data else "",
                          **({"error": res.error} if res.error else {})})
    n = jsonl.write(out, preds)
    print(f"{args.system}: {n}건 → {out}")
    print(f"채점: python -m cushion.evaluate --pred {out}")


if __name__ == "__main__":
    main()
