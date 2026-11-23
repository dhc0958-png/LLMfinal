"""합성 데이터 파이프라인 명령줄 도구.

  python -m cushion.pipeline demo                         # API 없이 가짜 백엔드로 전체 흐름 시험
  python -m cushion.pipeline seeds  --n 20                # 1단계: 정상 민원 생성 (기본 Claude API)
  python -m cushion.pipeline seeds  --n 20 --backend hf   # 1단계: 오픈 모델로 생성 (GPU 필요, 보통 Colab)
  python -m cushion.pipeline toxify                       # 2단계: 악성 민원 만들기
  python -m cushion.pipeline check                        # 정답 일관성 검사 + 통계
  python -m cushion.pipeline show   --k 5                 # 예시 눈으로 보기
  python -m cushion.pipeline export                       # 학습 파일(classifier_*, sft_*) 만들기
  python -m cushion.pipeline collect --state <파일>        # --mode batch 로 제출한 작업 결과 받기

노트북(Colab)에서는 모델을 한 번만 올리고 generate_seeds / generate_toxic 을 직접 반복 호출한다.
생성 결과는 자동 품질 검사(cushion.quality)를 통과한 것만 남고, 버린 것은 *.rejected.jsonl 에 이유와 함께 남는다.
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
import uuid
from collections import Counter
from pathlib import Path

from . import config, dataset, jsonl, quality
from . import seeds as seedmod
from . import toxify
from .llm import LLMResult, make_backend
from .public import norm

log = logging.getLogger("cushion")

SAMPLES = config.DATA_DIR / "seed" / "sample_clean.jsonl"
SYNTH = config.DATA_DIR / "synth"
BATCH_DIR = SYNTH / "batches"


def _samples() -> list[dict]:
    return list(jsonl.read(SAMPLES))


def _save(path: str | Path, records: list[dict], append: bool) -> None:
    path = Path(path)
    if append and path.exists():
        records = list(jsonl.read(path)) + records
    jsonl.write(path, records)


def _side(out_path: str | Path, kind: str, rows: list[dict]) -> None:
    """실패(failed)·품질 탈락(rejected) 기록은 항상 이어 쓴다."""
    if rows:
        _save(Path(out_path).with_suffix(f".{kind}.jsonl"), rows, append=True)


def _save_state(kind: str, batch_id: str, payload: dict) -> Path:
    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    path = BATCH_DIR / f"{kind}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps({"kind": kind, "batch_id": batch_id, **payload}, ensure_ascii=False, indent=1),
                    encoding="utf-8")
    return path


# 결과 → 레코드 (+ 품질 검사)
def _seed_records(results: list[LLMResult], metas: dict, source: str) -> tuple[list[dict], list[dict], list[dict]]:
    records, failures, rejected = [], [], []
    for r in sorted(results, key=lambda r: r.custom_id):
        if r.data is None:
            failures.append({"custom_id": r.custom_id, "error": r.error})
            continue
        for rec in seedmod.records_from_result(metas[r.custom_id], r.custom_id, r.data, source):
            reason = quality.check_seed(rec)
            if reason:
                rejected.append({"id": rec["id"], "reason": reason, "text": rec["text"]})
            else:
                records.append(rec)
    return records, failures, rejected


def _toxic_records(seed_rows: list[dict], plans: dict[str, list], toned: dict[str, LLMResult],
                   source: str) -> tuple[list[dict], list[dict], list[dict]]:
    records, failures, rejected = [], [], []
    for s in seed_rows:
        texts: dict[int, str | None] = {}
        for level in sorted({p.tone_level for p in plans[s["id"]] if p.tone_level > 0}):
            r = toned.get(toxify.tone_key(s["id"], level))
            if r is None or r.data is None:
                failures.append({"seed_id": s["id"], "level": level, "error": r.error if r else "missing"})
                texts[level] = None
                continue
            text = (r.data.get("text") or "").strip()
            reason = quality.check_tone(s["text"], text, level, s["requests"])
            if reason:
                rejected.append({"seed_id": s["id"], "level": level, "reason": reason, "text": text})
                texts[level] = None
            else:
                texts[level] = text
        for p in plans[s["id"]]:
            if p.tone_level == 0:
                records.append(toxify.finalize(s, p, None, "none"))
            elif texts.get(p.tone_level):
                records.append(toxify.finalize(s, p, texts[p.tone_level], source))
    return records, failures, rejected


def _retry_tone(backend, tasks: list, results: dict[str, LLMResult], seed_rows: list[dict],
                workers: int) -> tuple[dict[str, LLMResult], int]:
    """어조 검사에서 떨어진(또는 JSON 이 깨진) 요청만 다시 생성한다. 횟수는 synth.toml 의 tone_retries.
    오픈 모델은 같은 지시도 샘플링에 따라 통과하기도 해서, 버리기 전에 한두 번 더 시도하는 편이 싸다."""
    section = "hf" if backend.name == "hf" else "llm"
    retries = int(config.synth()[section].get("tone_retries", 0))
    seeds = {s["id"]: s for s in seed_rows}
    by_id = {t.custom_id: t for t in tasks}
    retried = 0
    for _ in range(retries):
        bad = []
        for cid, t in by_id.items():
            r = results.get(cid)
            if r is None or r.data is None:
                bad.append(t)
                continue
            s = seeds[t.meta["seed_id"]]
            if quality.check_tone(s["text"], (r.data.get("text") or "").strip(), t.meta["level"], s["requests"]):
                bad.append(t)
        if not bad:
            break
        retried += len(bad)
        log.info("어조 검사 탈락 %d건 다시 생성", len(bad))
        for r in backend.run(bad, workers=workers):
            if r.data is not None:
                results[r.custom_id] = r
    return results, retried


# 생성 함수 (명령줄·노트북 공용)
def generate_seeds(backend, n: int, out: str | Path = SYNTH / "seeds.jsonl", append: bool = False, seed: int = 0,
                   tag: str | None = None, per_request: int | None = None, workers: int = 4,
                   mode: str = "sync") -> dict:
    """정상 민원 n건 요청 → 품질 검사 → 중복 제거 → 저장. 이어 쓰기(append)면 id 가 겹치지 않게 tag 를 붙인다."""
    samples = _samples()
    if per_request is None and backend.name == "hf":
        per_request = config.synth()["hf"]["per_request"]
    if tag is None:
        tag = uuid.uuid4().hex[:6] if append else ""  # 이어 쓰기마다 다른 표시 → id 가 겹치지 않음
    tasks = seedmod.plan_seed_tasks(n, samples, random.Random(f"{seed}:{tag}"), per_request, tag)
    metas = {t.custom_id: t.meta for t in tasks}
    log.info("정상 민원 %d건 생성: 요청 %d개 (%s, %s)", n, len(tasks), backend.name, mode)

    if mode == "batch":
        batch_id = backend.submit_batch(tasks)
        state = _save_state("seeds", batch_id, {"output": str(out), "append": append,
                                                "model": backend.model, "metas": metas})
        log.info("배치 제출: %s\n결과 받기: python -m cushion.pipeline collect --state %s", batch_id, state)
        return {"batch_state": str(state)}

    results = backend.run(tasks, workers=workers)
    records, failures, rejected = _seed_records(results, metas, backend.name)
    return _finish_seeds(records, failures, rejected, out, append, requested=n)


def _finish_seeds(records, failures, rejected, out, append, requested) -> dict:
    out = Path(out)
    seen = {norm(r["text"]) for r in jsonl.read(out)} if append and out.exists() else set()
    unique = []
    for r in records:
        key = norm(r["text"])
        if key in seen:
            rejected.append({"id": r["id"], "reason": "중복", "text": r["text"]})
            continue
        seen.add(key)
        unique.append(r)
    _save(out, unique, append)
    _side(out, "failed", failures)
    _side(out, "rejected", rejected)
    stats = {"requested": requested, "kept": len(unique), "failed_requests": len(failures),
             "rejected": dict(Counter(x["reason"] for x in rejected))}
    log.info("정상 민원 %d건 저장 → %s  (품질 탈락 %s, 실패 요청 %d)", len(unique), out,
             stats["rejected"] or "없음", len(failures))
    return stats


def generate_toxic(backend, inp: str | Path = SYNTH / "seeds.jsonl", out: str | Path = SYNTH / "toxic.jsonl",
                   append: bool = False, limit: int = 0, variants: str | None = None, workers: int = 4,
                   mode: str = "sync") -> dict:
    """정상 민원 → 악성 민원. append 면 이미 만든 민원은 건너뛰어 이어서 만든다."""
    seed_rows = list(jsonl.read(inp))
    out = Path(out)
    if append and out.exists():
        done = {r["seed_id"] for r in jsonl.read(out)}
        seed_rows = [s for s in seed_rows if s["id"] not in done]
    remaining = len(seed_rows)
    if limit:
        seed_rows = seed_rows[:limit]
    variants = variants or config.synth()["toxify"].get("variants", "one")
    plans = {s["id"]: toxify.plans_for(s, variants) for s in seed_rows}
    tasks = toxify.tone_tasks(seed_rows, plans)
    log.info("악성화 %d건 (%s): 어조 변환 요청 %d개 (%s, %s)", len(seed_rows), variants, len(tasks), backend.name, mode)

    if mode == "batch":
        batch_id = backend.submit_batch(tasks)
        state = _save_state("toxify", batch_id, {
            "input": str(inp), "output": str(out), "append": append, "model": backend.model,
            "seed_ids": [s["id"] for s in seed_rows],
            "plans": {k: [p.to_dict() for p in v] for k, v in plans.items()},
        })
        log.info("배치 제출: %s\n결과 받기: python -m cushion.pipeline collect --state %s", batch_id, state)
        return {"batch_state": str(state)}

    results = {r.custom_id: r for r in (backend.run(tasks, workers=workers) if tasks else [])}
    results, retried = _retry_tone(backend, tasks, results, seed_rows, workers)
    records, failures, rejected = _toxic_records(seed_rows, plans, results, backend.name)
    _save(out, records, append)
    _side(out, "failed", failures)
    _side(out, "rejected", rejected)
    stats = {"seeds": len(seed_rows), "records": len(records), "remaining": remaining - len(seed_rows),
             "failed": len(failures), "retried": retried, "rejected": dict(Counter(x["reason"] for x in rejected))}
    log.info("악성 민원 %d건 저장 → %s  (품질 탈락 %s, 남은 정상 민원 %d건)", len(records), out,
             stats["rejected"] or "없음", stats["remaining"])
    return stats


# 명령
def cmd_seeds(args) -> int:
    backend = make_backend(args.backend, config.synth(), _samples(), args.model)
    generate_seeds(backend, args.n, args.out, args.append, args.seed, args.tag, args.per_request, args.workers,
                   args.mode)
    return 0


def cmd_toxify(args) -> int:
    backend = make_backend(args.backend, config.synth(), _samples(), args.model)
    generate_toxic(backend, args.inp, args.out, args.append, args.limit, args.variants, args.workers, args.mode)
    return 0


def cmd_collect(args) -> int:
    state = json.loads(Path(args.state).read_text(encoding="utf-8"))
    backend = make_backend("anthropic", config.synth(), [], state.get("model"))
    status, counts = backend.batch_status(state["batch_id"])
    log.info("배치 %s: %s %s", state["batch_id"], status, counts)
    if status != "ended":
        log.info("아직 처리 중입니다. 잠시 후 같은 명령을 다시 실행하세요.")
        return 0

    results = list(backend.batch_results(state["batch_id"]))
    if state["kind"] == "seeds":
        records, failures, rejected = _seed_records(results, state["metas"], "anthropic")
        _finish_seeds(records, failures, rejected, state["output"], state.get("append", False), len(state["metas"]))
        return 0
    wanted = set(state["seed_ids"])
    seed_rows = [s for s in jsonl.read(state["input"]) if s["id"] in wanted]
    plans = {k: [toxify.ToxPlan(**d) for d in v] for k, v in state["plans"].items()}
    records, failures, rejected = _toxic_records(seed_rows, plans, {r.custom_id: r for r in results}, "anthropic")
    _save(state["output"], records, state.get("append", False))
    _side(state["output"], "failed", failures)
    _side(state["output"], "rejected", rejected)
    log.info("악성 민원 %d건 → %s (품질 탈락 %d)", len(records), state["output"], len(rejected))
    return 0


def cmd_check(args) -> int:
    records = list(jsonl.read(args.inp))
    print(dataset.stats(records))
    errors = dataset.check(records)
    for side in ("rejected", "failed"):
        p = Path(args.inp).with_suffix(f".{side}.jsonl")
        if p.exists():
            reasons = Counter(r.get("reason") or r.get("error") for r in jsonl.read(p))
            print(f"\n[{'품질 탈락' if side == 'rejected' else '생성 실패'}] {sum(reasons.values())}건 {dict(reasons)}")
    if errors:
        print(f"\n문제 {len(errors)}건:")
        for e in errors[:30]:
            print("  -", e)
        return 1
    print("\n정답 일관성 검사 통과")
    return 0


def cmd_show(args) -> int:
    records = list(jsonl.read(args.inp))
    if args.intensity is not None:
        records = [r for r in records if r["intensity"] == args.intensity]
    rng = random.Random(args.seed)
    for r in rng.sample(records, k=min(args.k, len(records))):
        print(dataset.show(r), end="\n\n")
    return 0


def cmd_export(args) -> int:
    records = list(jsonl.read(args.inp))
    errors = dataset.check(records)
    if errors and not args.force:
        log.error("정답 일관성 문제 %d건이 있어 중단합니다. `check` 로 확인하세요 (무시하려면 --force).", len(errors))
        return 1
    counts = dataset.export(records, args.out_dir)
    for name, n in counts.items():
        log.info("  %-20s %6d건", name, n)
    log.info("→ %s", args.out_dir)
    return 0


def cmd_demo(args) -> int:
    """가짜 백엔드로 seeds → toxify → check → export → show 를 한 번에 실행."""
    out = config.DATA_DIR / "synth_mock"
    seeds_path, toxic_path = out / "seeds.jsonl", out / "toxic.jsonl"
    backend = make_backend("mock", config.synth(), _samples())
    for p in out.glob("*.jsonl"):
        p.unlink()
    generate_seeds(backend, args.n, seeds_path, seed=args.seed, tag="")
    generate_toxic(backend, seeds_path, toxic_path)
    steps = [
        cmd_check(argparse.Namespace(inp=toxic_path)),
        cmd_export(argparse.Namespace(inp=toxic_path, out_dir=config.DATA_DIR / "train_mock", force=False)),
    ]
    print()
    cmd_show(argparse.Namespace(inp=toxic_path, k=3, intensity=None, seed=args.seed))
    print("※ 가짜(mock) 백엔드 결과입니다. 형식 확인용이며 학습에 쓰면 안 됩니다.")
    return max(steps)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m cushion.pipeline", description="민원 쿠션 합성 데이터 파이프라인")
    sub = p.add_subparsers(dest="cmd", required=True)

    def llm_opts(sp):
        sp.add_argument("--backend", choices=["anthropic", "hf", "mock"], default="anthropic",
                        help="anthropic: Claude API / hf: 오픈 모델(GPU) / mock: 가짜(형식 시험용)")
        sp.add_argument("--mode", choices=["sync", "batch"], default="sync",
                        help="sync: 바로 실행 / batch: Claude 배치 API(50%% 저렴, 결과는 collect 로 받음)")
        sp.add_argument("--model", default=None, help="configs/synth.toml 의 모델 대신 쓸 모델")
        sp.add_argument("--workers", type=int, default=4, help="Claude 동시 요청 수")
        sp.add_argument("--append", action="store_true", help="기존 출력 뒤에 이어 쓰기 (이어서 만들기)")

    sp = sub.add_parser("seeds", help="1단계: 정상 민원 생성")
    sp.add_argument("--n", type=int, required=True, help="만들 민원 수")
    sp.add_argument("--out", default=SYNTH / "seeds.jsonl")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--tag", default=None, help="id 에 붙일 실행 표시 (기본: 이어 쓰기면 시각)")
    sp.add_argument("--per-request", type=int, default=None, help="요청 1번에 만들 민원 수")
    llm_opts(sp)
    sp.set_defaults(func=cmd_seeds)

    sp = sub.add_parser("toxify", help="2단계: 악성 민원 만들기")
    sp.add_argument("--in", dest="inp", default=SYNTH / "seeds.jsonl")
    sp.add_argument("--out", default=SYNTH / "toxic.jsonl")
    sp.add_argument("--limit", type=int, default=0, help="이번에 처리할 정상 민원 수 (0 = 전부)")
    sp.add_argument("--variants", choices=["one", "all"], default=None, help="민원 1건에서 만들 버전 수 (기본: 설정 파일)")
    llm_opts(sp)
    sp.set_defaults(func=cmd_toxify)

    sp = sub.add_parser("collect", help="배치 결과 받기")
    sp.add_argument("--state", required=True)
    sp.set_defaults(func=cmd_collect)

    sp = sub.add_parser("check", help="정답 일관성 검사 + 통계")
    sp.add_argument("--in", dest="inp", default=SYNTH / "toxic.jsonl")
    sp.set_defaults(func=cmd_check)

    sp = sub.add_parser("show", help="예시 보기")
    sp.add_argument("--in", dest="inp", default=SYNTH / "toxic.jsonl")
    sp.add_argument("--k", type=int, default=5)
    sp.add_argument("--intensity", type=int, default=None)
    sp.add_argument("--seed", type=int, default=0)
    sp.set_defaults(func=cmd_show)

    sp = sub.add_parser("export", help="학습 파일 만들기")
    sp.add_argument("--in", dest="inp", default=SYNTH / "toxic.jsonl")
    sp.add_argument("--out-dir", default=config.DATA_DIR / "train")
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=cmd_export)

    sp = sub.add_parser("demo", help="가짜 백엔드로 전체 흐름 시험")
    sp.add_argument("--n", type=int, default=60)
    sp.add_argument("--seed", type=int, default=0)
    sp.set_defaults(func=cmd_demo)
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except AttributeError:
            pass
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
