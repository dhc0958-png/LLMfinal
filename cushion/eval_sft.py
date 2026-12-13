"""학습한 정화 모델(LoRA 어댑터)로 test 민원 '전체'를 생성·채점하고, 틀린 유형을 분석한다.

  python -m cushion.eval_sft run --adapter DIR --out-dir DIR [--prior 이전_preds.jsonl ...] [--gpus 2]
  python -m cushion.eval_sft score --pred preds.jsonl --out-dir DIR      # 생성 없이 채점·분석만

- 이미 만든 예측(--prior, 예: 학습 노트북의 preds_test.jsonl 200건)은 다시 만들지 않는다 (탐욕 생성이라 결과 같음).
- 남은 민원은 GPU 마다 작업자 하나씩 나눠 생성하고, 배치마다 바로 파일에 써서 끊겨도 이어서 만든다.
- 분석: 라벨별 F1, 정당 항의를 지운 사례, 요구를 놓친 사례, 원문·정답에 없는 문장을 덧붙인 비율.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from . import config, jsonl
from .evaluate import containment, evaluate, format_report, load_gold, parse_prediction
from .train_sft import SFTConfig, load_examples

NOVEL_TH = 0.5     # 문장의 글자 2개 묶음 중 원문·정답에 있는 비율이 이보다 낮으면 '덧붙인 문장'


def _cfg(a) -> SFTConfig:
    return SFTConfig(model_name=a.model, main_dir=a.main_dir, gold_path=a.gold, out_dir=a.out_dir,
                     gen_batch_size=a.batch, max_new_tokens=a.max_new_tokens)


def test_examples(cfg: SFTConfig) -> list[dict]:
    rows = load_examples(SFTConfig(**{**asdict(cfg), "aux_ratio": 0.0}), "test")
    return [x for x in rows if x["task"] == "main"]


def _read_preds(paths) -> dict[str, dict]:
    out = {}
    for p in paths:
        if Path(p).exists():
            for r in jsonl.read(p):
                if r.get("id"):
                    out[r["id"]] = r
    return out


# 생성
def worker(a) -> None:
    cfg = _cfg(a)
    todo_ids = set(json.loads(Path(a.todo).read_text(encoding="utf-8")))
    examples = [x for x in test_examples(cfg) if x["id"] in todo_ids]
    out = Path(a.shard_out)
    done = set(_read_preds([out]))
    examples = [x for x in examples if x["id"] not in done]
    tag = f"[gpu{a.shard}]"
    print(f"{tag} 생성할 민원 {len(examples)}건 (이미 {len(done)}건)", flush=True)
    if not examples:
        return
    if a.fake:   # 시험용: 모델 없이 원문을 그대로 답으로
        gen = lambda batch: [{"id": x["id"], "output": json.dumps({"cleaned": x["messages"][1]["content"]},
                                                                   ensure_ascii=False)} for x in batch]
    else:
        from .train_sft import generate, load_model

        base, tok, *_ = load_model(cfg)
        if a.adapter == "none":   # 학습 전 모델: 어댑터 없이 지시만 (JSON 모양은 시스템 프롬프트로 알려 줌)
            from .baselines import zero_shot_system

            model, system = base, zero_shot_system()
            examples = [{**x, "messages": [{"role": "system", "content": system}] + x["messages"][1:]}
                        for x in examples]
        else:
            from peft import PeftModel

            model = PeftModel.from_pretrained(base, a.adapter)
        gen = lambda batch: generate(model, tok, batch, cfg)
    t0 = time.time()
    for i in range(0, len(examples), cfg.gen_batch_size):
        batch = examples[i:i + cfg.gen_batch_size]
        preds = gen(batch)
        with out.open("a", encoding="utf-8") as f:
            for p in preds:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        n = min(i + cfg.gen_batch_size, len(examples))
        print(f"{tag} {n}/{len(examples)}  ({(time.time() - t0) / n:.1f}초/건)", flush=True)


def _gpus(n: int | None) -> list[str]:
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        ids = [g for g in os.environ["CUDA_VISIBLE_DEVICES"].split(",") if g.strip()]
    else:
        try:
            out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30).stdout
            ids = [str(i) for i, l in enumerate(out.splitlines()) if l.startswith("GPU")]
        except (OSError, subprocess.SubprocessError):
            ids = []
    ids = ids or ["0"]
    return ids[:n] if n else ids


def run(a) -> None:
    cfg = _cfg(a)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    test = test_examples(cfg)
    prior = _read_preds(a.prior or [])
    prior = {k: v for k, v in prior.items() if k in {x["id"] for x in test}}
    shard_files = sorted(out_dir.glob("preds.gpu*.jsonl"))
    have = {**prior, **_read_preds(shard_files)}
    todo = [x["id"] for x in test if x["id"] not in have]
    gpus = _gpus(a.gpus)
    print(f"test 민원 {len(test)}건: 이전 예측 {len(prior)}건 재사용, 이어서 {len(have) - len(prior)}건, "
          f"새로 {len(todo)}건 → GPU {len(gpus)}개", flush=True)

    procs = []
    for k, g in enumerate(gpus):
        part = todo[k::len(gpus)]
        if not part:
            continue
        todo_file = out_dir / f"todo.gpu{k}.json"
        todo_file.write_text(json.dumps(part), encoding="utf-8")
        cmd = [sys.executable, "-m", "cushion.eval_sft", "worker", "--shard", str(k), "--todo", str(todo_file),
               "--shard-out", str(out_dir / f"preds.gpu{k}.jsonl"), "--adapter", a.adapter, "--model", a.model,
               "--main-dir", a.main_dir, "--gold", a.gold, "--out-dir", a.out_dir, "--batch", str(a.batch),
               "--max-new-tokens", str(a.max_new_tokens)] + (["--fake"] if a.fake else [])
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": g, "PYTHONIOENCODING": "utf-8"}
        procs.append(subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      encoding="utf-8", errors="replace"))

    def pump(p):
        for line in p.stdout:
            if "Warning" not in line and "warn(" not in line:
                print(line.rstrip(), flush=True)

    threads = [threading.Thread(target=pump, args=(p,), daemon=True) for p in procs]
    for t in threads:
        t.start()
    codes = [p.wait() for p in procs]
    for t in threads:
        t.join(timeout=10)
    merged = {**prior, **_read_preds(sorted(out_dir.glob("preds.gpu*.jsonl")))}
    preds = [merged[x["id"]] for x in test if x["id"] in merged]
    jsonl.write(out_dir / "preds_test_full.jsonl", preds)
    print(f"생성 끝 (종료 코드 {codes}): 예측 {len(preds)}/{len(test)}건 → {out_dir / 'preds_test_full.jsonl'}",
          flush=True)
    score_and_analyze(a.gold, preds, out_dir)


# 채점·분석
def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?。])\s+|\n+", text) if len(s.strip()) >= 6]


def label_f1(gold_by_id: dict, parsed: dict) -> dict:
    tp, fp, fn = Counter(), Counter(), Counter()
    for pid, p in parsed.items():
        g = set(gold_by_id[pid]["labels"])
        q = set(p.get("risk_labels") or [])
        for l in g & q:
            tp[l] += 1
        for l in q - g:
            fp[l] += 1
        for l in g - q:
            fn[l] += 1
    out = {}
    for l in sorted(set(tp) | set(fp) | set(fn)):
        pr = tp[l] / (tp[l] + fp[l]) if tp[l] + fp[l] else 0.0
        rc = tp[l] / (tp[l] + fn[l]) if tp[l] + fn[l] else 0.0
        out[l] = {"f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0, "precision": pr, "recall": rc,
                  "support": tp[l] + fn[l]}
    return out


def analyze(gold_rows: list[dict], preds: list[dict], k: int = 3) -> dict:
    gold_by_id = {g["id"]: g for g in gold_rows}
    parsed = {}
    for p in preds:
        if p.get("id") in gold_by_id:
            parsed[p["id"]] = parse_prediction(p)[0]

    legit_total, legit_drop = 0, []
    req_total, req_miss = 0, []
    novel_rows, novel_sents, all_sents = [], 0, 0
    for pid, p in parsed.items():
        g = gold_by_id[pid]
        cleaned = p.get("cleaned") or ""
        for sp in g["spans"]:
            if sp["label"] == "LEGIT_ESCALATION":
                legit_total += 1
                if containment(sp["text"], cleaned) < 0.6:
                    legit_drop.append({"id": pid, "intensity": g["intensity"], "legit": sp["text"], "cleaned": cleaned})
        for q in g["requirements"]["requests"]:
            req_total += 1
            if containment(q["target"], cleaned) < 0.6:
                req_miss.append({"id": pid, "intensity": g["intensity"], "type": q["type"], "target": q["target"],
                                 "cleaned": cleaned})
        source = g["text"] + " " + g["clean_text"]
        sents = _sentences(cleaned)
        novel = [s for s in sents if containment(s, source) < NOVEL_TH]
        all_sents += len(sents)
        novel_sents += len(novel)
        if novel:
            novel_rows.append({"id": pid, "intensity": g["intensity"], "novel": novel, "input": g["text"]})

    by_int_drop = Counter(x["intensity"] for x in legit_drop)
    by_type_miss = Counter(x["type"] for x in req_miss)
    by_type_all = Counter(q["type"] for pid in parsed for q in gold_by_id[pid]["requirements"]["requests"])
    return {
        "n": len(parsed),
        "label_f1": label_f1(gold_by_id, parsed),
        "legit": {"total": legit_total, "dropped": len(legit_drop), "by_intensity": dict(by_int_drop),
                  "examples": legit_drop[:k]},
        "requests": {"total": req_total, "missed": len(req_miss),
                     "miss_rate_by_type": {t: by_type_miss[t] / by_type_all[t] for t in by_type_all},
                     "examples": req_miss[:k]},
        "novel": {"rows_with_novel": len(novel_rows), "row_rate": len(novel_rows) / max(1, len(parsed)),
                  "sentence_rate": novel_sents / max(1, all_sents), "examples": novel_rows[:k]},
    }


def format_analysis(an: dict) -> str:
    lab = {"RUDE": "무례", "PROFANITY": "욕설", "INSULT": "모욕", "DISCRIMINATION": "차별", "THREAT": "협박",
           "INTIMIDATION": "부당 압박", "PRIVACY": "사생활·스토킹", "SEXUAL": "성희롱"}
    L = [f"[오류 분석] 예측 {an['n']}건", "  위험 라벨별 F1 (정답 수)"]
    for k, v in an["label_f1"].items():
        L.append(f"    {lab.get(k, k):<10} F1 {v['f1']:.2f}  P {v['precision']:.2f}  R {v['recall']:.2f}  ({v['support']})")
    lg = an["legit"]
    L.append(f"  정당 항의 문구 {lg['total']}개 중 지운 것 {lg['dropped']}개, 강도별 {lg['by_intensity']}")
    for e in lg["examples"]:
        L.append(f"    - (강도 {e['intensity']}) 지운 문구: {e['legit']}")
        L.append(f"      정화문: {e['cleaned'][:160]}")
    rq = an["requests"]
    L.append(f"  정답 요구 {rq['total']}개 중 정화문에서 빠진 것 {rq['missed']}개")
    L.append("    유형별 누락률: " + ", ".join(f"{t} {r * 100:.0f}%" for t, r in sorted(rq["miss_rate_by_type"].items(),
                                                                                  key=lambda x: -x[1])))
    for e in rq["examples"]:
        L.append(f"    - (강도 {e['intensity']}, {e['type']}) 빠진 요구: {e['target']}")
        L.append(f"      정화문: {e['cleaned'][:160]}")
    nv = an["novel"]
    L.append(f"  원문·정답에 없는 문장을 덧붙인 정화문 {nv['rows_with_novel']}건 ({nv['row_rate'] * 100:.1f}%), "
             f"전체 문장 중 {nv['sentence_rate'] * 100:.1f}%")
    for e in nv["examples"]:
        L.append(f"    - (강도 {e['intensity']}) 덧붙인 문장: {' / '.join(e['novel'])[:160]}")
    return "\n".join(L)


def score_and_analyze(gold_path: str, preds: list[dict], out_dir: Path) -> dict:
    gold = load_gold(gold_path, "test")
    res = evaluate(gold, preds)
    print(format_report(res, "민원 쿠션 3B (test 전체)"), flush=True)
    an = analyze(gold, preds)
    print("\n" + format_analysis(an), flush=True)
    (out_dir / "eval_full.json").write_text(json.dumps({"metrics": res, "analysis": an}, ensure_ascii=False, indent=1),
                                            encoding="utf-8")
    return {"metrics": res, "analysis": an}


def main() -> None:
    ap = argparse.ArgumentParser(description="정화 모델 test 전체 평가·오류 분석")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "worker", "score"):
        sp = sub.add_parser(name)
        sp.add_argument("--gold", default=str(config.DATA_DIR / "synth" / "toxic.jsonl"))
        sp.add_argument("--out-dir", default=str(config.ROOT / "outputs" / "cleaner_eval"))
        if name == "score":
            sp.add_argument("--pred", required=True, nargs="+")
            continue
        sp.add_argument("--adapter", required=True, help="LoRA 어댑터 폴더, 또는 none (학습 전 모델에 지시만)")
        sp.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
        sp.add_argument("--main-dir", default=str(config.DATA_DIR / "train"))
        sp.add_argument("--batch", type=int, default=16)
        sp.add_argument("--max-new-tokens", type=int, default=768)
        sp.add_argument("--fake", action="store_true", help=argparse.SUPPRESS)
        if name == "run":
            sp.add_argument("--prior", nargs="*", default=[])
            sp.add_argument("--gpus", type=int, default=None)
        else:
            sp.add_argument("--shard", type=int, required=True)
            sp.add_argument("--todo", required=True)
            sp.add_argument("--shard-out", required=True)
    a = ap.parse_args()
    if a.cmd == "run":
        run(a)
    elif a.cmd == "worker":
        worker(a)
    else:
        out = Path(a.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        preds = list(_read_preds(a.pred).values())
        score_and_analyze(a.gold, preds, out)


if __name__ == "__main__":
    main()
