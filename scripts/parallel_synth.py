"""GPU 여러 개로 합성 민원 만들기 (Kaggle T4 x2 등) — GPU 마다 모델을 하나씩 올린 작업자 프로세스를 띄운다.

  python scripts/parallel_synth.py pilot --syn-dir D --target 1500        # GPU 하나로 시범: 품질·속도·예상 시간
  python scripts/parallel_synth.py run   --syn-dir D --target 1500 --budget-h 10

- 작업자 k 는 자기 파일(seeds.gpuK.jsonl, toxic.gpuK.jsonl)에만 쓰고, 끝나면 부모가 seeds.jsonl / toxic.jsonl 로 합친다.
- D 에 이전 결과(seeds.jsonl, toxic.jsonl)가 있으면 이어서 만든다: 정상 민원은 목표까지만 더 만들고,
  아직 악성화하지 않은 이전 정상 민원은 작업자들이 나눠서 처리한다.
- 시간 예산의 seed_share(기본 55%)까지 정상 민원을 만들고, 95% 가 되면 저장하고 끝낸다(Kaggle 12시간 한도 대비).
"""
from __future__ import annotations

import argparse
import math
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def visible_gpus() -> list[str]:
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env is not None:
        return [g for g in env.split(",") if g.strip() != ""]
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30).stdout
        n = sum(1 for line in out.splitlines() if line.startswith("GPU"))
    except (OSError, subprocess.SubprocessError):
        n = 0
    return [str(i) for i in range(n)]


def count(path: Path) -> int:
    if not path.exists():
        return 0
    with open(path, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def shards(d: Path, base: str, side: str = "") -> list[Path]:
    pat = re.compile(rf"{base}\.gpu\d+{re.escape(side)}\.jsonl")
    return sorted(p for p in d.glob(f"{base}.gpu*.jsonl") if pat.fullmatch(p.name))


def total_seeds(d: Path) -> int:
    return count(d / "seeds.jsonl") + sum(count(p) for p in shards(d, "seeds"))


def _backend(a):
    from cushion import config
    from cushion.llm import make_backend
    from cushion.pipeline import _samples

    if a.backend == "mock":  # 노트북 CPU 에서 흐름만 시험할 때
        return make_backend("mock", config.synth(), _samples())
    return make_backend("hf", config.synth(), [], a.model)


def _setup_worker_env(gpu: str) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu  # torch 를 불러오기 전에 정해야 한다
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import logging

    logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)


# 합치기
def merge(d: Path) -> dict:
    """작업자 파일들을 본 파일로 합친다. 정상 민원은 글자 기준 중복을 지우고, 지운 민원의 악성 레코드도 뺀다."""
    from cushion import jsonl
    from cushion.public import norm

    dropped: set[str] = set()
    main = d / "seeds.jsonl"
    parts = shards(d, "seeds")
    if parts:
        rows = list(jsonl.read(main)) if main.exists() else []
        seen = {norm(r["text"]) for r in rows}
        for p in parts:
            for r in jsonl.read(p):
                key = norm(r["text"])
                if key in seen:
                    dropped.add(r["id"])
                    continue
                seen.add(key)
                rows.append(r)
        jsonl.write(main, rows)
    main = d / "toxic.jsonl"
    parts = shards(d, "toxic")
    if parts:
        rows = list(jsonl.read(main)) if main.exists() else []
        for p in parts:
            rows += [r for r in jsonl.read(p) if r.get("seed_id") not in dropped]
        jsonl.write(main, rows)
    for base in ("seeds", "toxic"):
        for side in (".rejected", ".failed"):
            parts = shards(d, base, side)
            if parts:
                target = d / f"{base}{side}.jsonl"
                rows = list(jsonl.read(target)) if target.exists() else []
                for p in parts:
                    rows += list(jsonl.read(p))
                jsonl.write(target, rows)
    for p in shards(d, "seeds") + shards(d, "toxic") + [q for b in ("seeds", "toxic") for s in (".rejected", ".failed")
                                                         for q in shards(d, b, s)] + list(d.glob("toxin.gpu*.jsonl")):
        p.unlink()
    return {"seeds": count(d / "seeds.jsonl"), "toxic": count(d / "toxic.jsonl"), "dup_dropped": len(dropped)}


# 작업자 (GPU 하나)
def worker(a) -> int:
    _setup_worker_env(a.gpu)
    from cushion import config, jsonl
    from cushion.llm import make_backend
    from cushion.pipeline import generate_seeds, generate_toxic

    d, k, n = Path(a.syn_dir), a.index, a.ngpu
    backend = _backend(a)
    mine = d / f"seeds.gpu{k}.jsonl"

    stalls = 0
    while time.time() < a.seeds_until:
        need = a.target - total_seeds(d)
        if need <= 0:
            break
        st = generate_seeds(backend, min(a.chunk, math.ceil(need / n)), mine, append=True)
        print(f"정상 민원 누적 {total_seeds(d)}/{a.target} (이번 {st['kept']}건, 탈락 {st['rejected'] or '없음'})", flush=True)
        stalls = stalls + 1 if st["kept"] == 0 else 0
        if stalls >= 3:
            print("세 번 연속 하나도 통과하지 못해 정상 민원 생성을 멈춤", flush=True)
            break

    # 악성화: 내가 만든 정상 민원 + 이전 실행에서 남은 정상 민원 중 내 몫(k 번째마다)
    done = {r["seed_id"] for r in jsonl.read(d / "toxic.jsonl")} if (d / "toxic.jsonl").exists() else set()
    prior = [s for i, s in enumerate(jsonl.read(d / "seeds.jsonl"))
             if i % n == k and s["id"] not in done] if (d / "seeds.jsonl").exists() else []
    tin, tout = d / f"toxin.gpu{k}.jsonl", d / f"toxic.gpu{k}.jsonl"
    jsonl.write(tin, prior + (list(jsonl.read(mine)) if mine.exists() else []))
    while time.time() < a.until:
        st = generate_toxic(backend, tin, tout, append=True, limit=a.tox_chunk, variants="all")
        print(f"악성 민원 {count(tout)}건 (남은 정상 민원 {st['remaining']}, 재시도 {st.get('retried', 0)}, "
              f"탈락 {st['rejected'] or '없음'})", flush=True)
        if st["remaining"] == 0 or st["seeds"] == 0:
            break
    else:
        print("시간 예산 소진 → 여기까지 저장", flush=True)
    return 0


# 시범 (GPU 하나)
def pilot(a) -> int:
    gpus = visible_gpus() or ["0"]
    _setup_worker_env(gpus[0])
    from cushion import config
    from cushion.llm import make_backend
    from cushion.pipeline import generate_seeds, generate_toxic

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for p in out.glob("*.jsonl"):
        p.unlink()
    backend = _backend(a)
    t0 = time.time()
    s = generate_seeds(backend, a.n, out / "seeds.jsonl", tag="pilot")
    t1 = time.time()
    x = generate_toxic(backend, out / "seeds.jsonl", out / "toxic.jsonl", variants="all")
    t2 = time.time()
    print("정상 민원:", s, "\n악성 민원:", x, flush=True)
    if s["kept"]:
        per_seed = (t1 - t0) / s["kept"] + (t2 - t1) / max(x["seeds"], 1)
        left = max(a.target - total_seeds(Path(a.syn_dir)), 0) if a.syn_dir else a.target
        kept = x["records"] / max(x["seeds"] * 7, 1)   # 민원 1건 → 최대 7개
        print(f"정상 민원 1건당 약 {per_seed:.0f}초 (GPU 1개) → 남은 {left}건을 GPU {len(gpus)}개로 약 "
              f"{per_seed * left / len(gpus) / 3600:.1f}시간 | 학습 예시 생존율 {kept:.0%} (1차 Qwen: 약 63%)", flush=True)
    return 0


# 부모: 작업자 띄우고 기다렸다가 합치기
def _forward(proc: subprocess.Popen, prefix: str) -> None:
    for line in proc.stdout:
        line = line.rstrip()
        if line and "it/s]" not in line and "Loading checkpoint" not in line:
            print(f"{prefix} {line}", flush=True)


def run(a) -> int:
    d = Path(a.syn_dir)
    d.mkdir(parents=True, exist_ok=True)
    left = merge(d)  # 이전 실행이 합치기 전에 끊겼다면 먼저 정리
    gpus = visible_gpus() or ["0"]
    t0 = time.time()
    seeds_until = t0 + a.budget_h * 3600 * a.seed_share
    until = t0 + a.budget_h * 3600 * 0.95
    print(f"시작: 정상 민원 {left['seeds']}건, 악성 민원 {left['toxic']}건 → 목표 정상 민원 {a.target}건, "
          f"GPU {len(gpus)}개, 예산 {a.budget_h}시간", flush=True)
    procs = []
    for k, gpu in enumerate(gpus):
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "worker", "--gpu", gpu, "--index", str(k),
               "--ngpu", str(len(gpus)), "--syn-dir", str(d), "--target", str(a.target), "--chunk", str(a.chunk),
               "--tox-chunk", str(a.tox_chunk), "--seeds-until", str(seeds_until), "--until", str(until)]
        if a.model:
            cmd += ["--model", a.model]
        cmd += ["--backend", a.backend]
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                             encoding="utf-8", errors="replace", env=env)
        th = threading.Thread(target=_forward, args=(p, f"[gpu{k}]"), daemon=True)
        th.start()
        procs.append((p, th))
    codes = []
    for p, th in procs:
        codes.append(p.wait())
        th.join(timeout=10)
    res = merge(d)
    print(f"끝 ({(time.time() - t0) / 3600:.1f}시간, 종료 코드 {codes}): 정상 민원 {res['seeds']}건, "
          f"악성 민원 {res['toxic']}건 (작업자 간 중복 {res['dup_dropped']}건 제거)", flush=True)
    return 0 if all(c == 0 for c in codes) else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("pilot", "run", "worker"):
        sp = sub.add_parser(name)
        sp.add_argument("--syn-dir", default=str(ROOT / "data" / "synth"))
        sp.add_argument("--target", type=int, default=1500, help="정상 민원 목표 (이전 결과 포함)")
        sp.add_argument("--model", default=None, help="configs/synth.toml [hf] 의 모델 대신")
        sp.add_argument("--backend", choices=["hf", "mock"], default="hf", help=argparse.SUPPRESS)
        if name == "pilot":
            sp.add_argument("--n", type=int, default=6)
            sp.add_argument("--out", default="/tmp/pilot")
        else:
            sp.add_argument("--chunk", type=int, default=60, help="작업자가 한 번에 만들 정상 민원 수")
            sp.add_argument("--tox-chunk", type=int, default=50, help="작업자가 한 번에 악성화할 정상 민원 수")
        if name == "run":
            sp.add_argument("--budget-h", type=float, default=10.0)
            sp.add_argument("--seed-share", type=float, default=0.55)
        if name == "worker":
            sp.add_argument("--gpu", required=True)
            sp.add_argument("--index", type=int, required=True)
            sp.add_argument("--ngpu", type=int, required=True)
            sp.add_argument("--seeds-until", type=float, required=True)
            sp.add_argument("--until", type=float, required=True)
    a = ap.parse_args(argv)
    return {"pilot": pilot, "run": run, "worker": worker}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
