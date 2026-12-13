"""차별·혐오 추가 데이터로 분류기를 이어 학습한다 (노트북 CPU, 중간 저장 후 이어하기).

  python scripts/train_disc.py                 # 이어 학습 → outputs/classifier_v7
  python scripts/train_disc.py --limit 1500 --out outputs/classifier_v7_smoke   # 시험 실행
  python scripts/train_disc.py --recipe gender --base outputs/classifier_v7mix --out outputs/classifier_v8 --lr 1e-5
                                               # 성별 혐오 사전 문장으로 이어 학습
  python scripts/train_disc.py --recipe large --base outputs/classifier_large --out outputs/classifier_large_ai --lr 1e-5
                                               # 큰 모델에 AI Hub 를 짧게 더 학습 (KoSBi 엄격)
  python scripts/train_disc.py --recipe kosbi --base outputs/classifier_v7mix --out outputs/classifier_v9 --lr 1e-5
                                               # KoSBi 정답 정리 (중립 집단 언급을 차별로 보는 버릇 줄이기)
  python scripts/train_disc.py --recipe extra --base outputs/classifier_v7mix --out outputs/classifier_v10 --lr 1e-5
                                               # DC 가짜 라벨 + KoBBQ 중립 + KoSBi 엄격 (scripts/build_extra.py 먼저)
  python scripts/train_disc.py --recipe ethics --base outputs/classifier_v7mix --out outputs/classifier_v11 --lr 1e-5
                                               # EthicsAI 학습 절반 (scripts/split_ethicsai.py 먼저) + 복습
  python scripts/train_disc.py --recipe max --base outputs/classifier_v7mix --out outputs/classifier_v12 --lr 1e-5
                                               # v10·v11 의 새 데이터를 한꺼번에 + 집단을 말하는 정상 문장(AI 답변·KoBBQ·KoSBi 정상)
  python scripts/train_disc.py --recipe large2ai --base outputs/classifier_large2 --out outputs/classifier_large2_ai --lr 1e-5
                                               # Kaggle large2 에 AI Hub 더하기 + large2 새 데이터 복습 (약 10시간)

학습: AI Hub(차별·성희롱 전부) + 새 공개(KoMultiText, HateScore, KoSBi 일부) + 기존 공개 일부(잊지 않게 복습)
      + 합성 민원 전부(문장 단위 포함). 1 epoch. 같은 명령을 다시 실행하면 저장한 곳부터 이어 한다.
AI Hub 문장을 배운 모델이라 outputs/ 밖(깃·Kaggle)으로 내보내지 않는다.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

import torch  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup  # noqa: E402

from cushion import config, jsonl  # noqa: E402
from cushion.train_classifier import ClsConfig, best_thresholds, compute_pos_weight, label_metrics, row_weight  # noqa: E402

NAMES = config.classifier_labels()
D = NAMES.index("DISCRIMINATION")
DATA = config.DATA_DIR


def read(d: str, split: str) -> list[dict]:
    p = DATA / d / f"classifier_{split}.jsonl"
    return list(jsonl.read(p)) if p.exists() else []


def is_clean(r: dict) -> bool:
    return not any(r["labels"])


def take(rows: list[dict], n: int, rng: random.Random) -> list[dict]:
    return rng.sample(rows, min(n, len(rows)))


def build_train(rng: random.Random) -> list[dict]:
    ai = read("disc_aihub", "train")
    pos = [r for r in ai if any(r["labels"])]
    none558 = [r for r in ai if is_clean(r) and r["source"] == "aihub558"]
    normal = [r for r in ai if is_clean(r) and r["source"] == "aihub71833"]
    new = read("disc_public", "train")
    kosbi = [r for r in new if r["source"] == "kosbi"]
    old = read("public", "train")
    parts = {
        "AI Hub 유해": pos,
        "AI Hub 558 정상·비난": take(none558, 20000, rng),
        "AI Hub 71833 정상": take(normal, 9000, rng),
        "KoMulti·HateScore": [r for r in new if r["source"] != "kosbi"],
        "KoSBi 편견": take([r for r in kosbi if r["labels"][D]], 8000, rng),
        "KoSBi 정상": take([r for r in kosbi if not r["labels"][D]], 8000, rng),
        "기존 공개 유해": take([r for r in old if any(r["labels"])], 18000, rng),
        "기존 공개 정상": take([r for r in old if is_clean(r)], 14000, rng),
        "합성 민원": read("train", "train"),
        "합성 문장": read("train_sent", "train"),
    }
    for k, v in parts.items():
        print(f"  {k:<20}{len(v):>8,}  차별 {sum(r['labels'][D] for r in v):,}")
    return [r for v in parts.values() for r in v]


def build_gender(rng: random.Random) -> list[dict]:
    """성별 혐오 사전으로 만든 민원 문장(scripts/build_gender.py) + 잊지 않게 복습할 문장."""
    ai = read("disc_aihub", "train")
    old = read("public", "train")
    new = read("disc_public", "train")
    parts = {
        "성별 혐오 사전 문장": read("gender", "train"),
        "기존 공개 유해": take([r for r in old if any(r["labels"])], 6000, rng),
        "기존 공개 정상": take([r for r in old if is_clean(r)], 6000, rng),
        "새 공개": take(new, 4000, rng),
        "AI Hub 유해": take([r for r in ai if any(r["labels"])], 3000, rng),
        "AI Hub 정상": take([r for r in ai if is_clean(r)], 2000, rng),
        "합성 민원": take(read("train", "train"), 2000, rng),
        "합성 문장": take(read("train_sent", "train"), 3000, rng),
    }
    for k, v in parts.items():
        print(f"  {k:<20}{len(v):>8,}  차별 {sum(r['labels'][D] for r in v):,}")
    return [r for v in parts.values() for r in v]


def strict_kosbi(rows: list[dict]) -> list[dict]:
    """KoSBi 차별=1 가운데 세부 라벨이 편견·차별이 아닌 것(undefined·고정관념)은 차별 '모름' 으로 가린다."""
    from cushion.public_extra import kosbi_strict, loose

    keep, out, n = kosbi_strict(), [], 0
    for r in rows:
        if r["source"] == "kosbi" and r["labels"][D] and loose(r["text"]) not in keep:
            r = dict(r, mask=[0 if i == D else m for i, m in enumerate(r["mask"])])
            n += 1
        out.append(r)
    print(f"  KoSBi 엄격: 차별 정답 {n:,}개를 '모름' 으로 가림")
    return out


def build_large(rng: random.Random) -> list[dict]:
    """큰 모델(Kaggle, AI Hub 없이 학습)에 AI Hub 를 짧게 더 가르친다. 공개 데이터엔 성희롱 정답이 없어 AI Hub 558 이 유일한 출처."""
    ai = read("disc_aihub", "train")
    old = read("public", "train")
    parts = {
        "AI Hub 유해": take([r for r in ai if any(r["labels"])], 20000, rng),
        "AI Hub 558 정상·비난": take([r for r in ai if is_clean(r) and r["source"] == "aihub558"], 6000, rng),
        "AI Hub 71833 정상": take([r for r in ai if is_clean(r) and r["source"] == "aihub71833"], 4000, rng),
        "새 공개": strict_kosbi(take(read("disc_public", "train"), 6000, rng)),
        # 집단을 말하기만 한 중립 문장을 차별로 보는 버릇을 줄인다 (KoSBi 엄격 시험에서 정상 오탐 46~63%)
        "KoSBi 정상": take([r for r in read("disc_public", "train") if r["source"] == "kosbi" and is_clean(r)], 4000, rng),
        "기존 공개 유해": take([r for r in old if any(r["labels"])], 6000, rng),
        "기존 공개 정상": take([r for r in old if is_clean(r)], 6000, rng),
        "합성 민원": take(read("train", "train"), 2000, rng),
        "합성 문장": take(read("train_sent", "train"), 3000, rng),
    }
    for k, v in parts.items():
        print(f"  {k:<20}{len(v):>8,}  차별 {sum(r['labels'][D] for r in v):,}")
    return [r for v in parts.values() for r in v]


def build_kosbi(rng: random.Random) -> list[dict]:
    """KoSBi 정답 정리: 편견·차별 세부 라벨만 차별로, 집단을 말하기만 한 중립 문장은 정상으로 다시 가르친다 + 복습."""
    new = read("disc_public", "train")
    kosbi = strict_kosbi([r for r in new if r["source"] == "kosbi"])
    ai = read("disc_aihub", "train")
    old = read("public", "train")
    parts = {
        "KoSBi 편견·차별": [r for r in kosbi if r["labels"][D] and r["mask"][D]],
        "KoSBi 정상": take([r for r in kosbi if is_clean(r)], 8000, rng),
        "KoMulti·HateScore": take([r for r in new if r["source"] != "kosbi"], 4000, rng),
        "기존 공개 유해": take([r for r in old if any(r["labels"])], 6000, rng),
        "기존 공개 정상": take([r for r in old if is_clean(r)], 6000, rng),
        "AI Hub 유해": take([r for r in ai if any(r["labels"])], 3000, rng),
        "AI Hub 정상": take([r for r in ai if is_clean(r)], 2000, rng),
        "합성 민원": take(read("train", "train"), 2000, rng),
        "합성 문장": take(read("train_sent", "train"), 3000, rng),
    }
    for k, v in parts.items():
        print(f"  {k:<20}{len(v):>8,}  차별 {sum(r['labels'][D] for r in v):,}")
    return [r for v in parts.values() for r in v]


def build_extra(rng: random.Random) -> list[dict]:
    """12/10 새 데이터: DC 댓글 가짜 라벨(섞음·TTA 둘 다 확신) + KoBBQ 중립 집단 언급 + KoSBi 엄격 + 복습."""
    ex = config.DATA_DIR / "disc_extra"
    pl = list(jsonl.read(ex / "pseudo_train.jsonl"))
    new = read("disc_public", "train")
    kosbi = strict_kosbi([r for r in new if r["source"] == "kosbi"])
    ai = read("disc_aihub", "train")
    old = read("public", "train")
    parts = {
        "DC 가짜 라벨 차별": take([r for r in pl if r["labels"][D]], 5000, rng),
        "DC 가짜 라벨 정상": take([r for r in pl if not r["labels"][D]], 6000, rng),
        "KoBBQ 중립": list(jsonl.read(ex / "kobbq_train.jsonl")),
        "KoSBi 편견·차별": [r for r in kosbi if r["labels"][D] and r["mask"][D]],
        "KoSBi 정상": take([r for r in kosbi if is_clean(r)], 4000, rng),
        "KoMulti·HateScore": take([r for r in new if r["source"] != "kosbi"], 4000, rng),
        "기존 공개 유해": take([r for r in old if any(r["labels"])], 6000, rng),
        "기존 공개 정상": take([r for r in old if is_clean(r)], 6000, rng),
        "AI Hub 유해": take([r for r in ai if any(r["labels"])], 3000, rng),
        "AI Hub 정상": take([r for r in ai if is_clean(r)], 2000, rng),
        "합성 민원": take(read("train", "train"), 2000, rng),
        "합성 문장": take(read("train_sent", "train"), 3000, rng),
    }
    for k, v in parts.items():
        print(f"  {k:<20}{len(v):>8,}  차별 {sum(r['labels'][D] for r in v):,}")
    return [r for v in parts.values() for r in v]


def build_ethics(rng: random.Random) -> list[dict]:
    """12/12: EthicsAI-B17 학습 절반(대화 단위, 주제별 고르게 나눔)을 두 번 + 섞음을 만든 데이터 복습.
    섞음이 약했던 사회경제·학력·육아·결혼 고정관념을 직접 가르친다. 나머지 절반은 시험에만 쓴다."""
    eth = list(jsonl.read(config.DATA_DIR / "raw" / "ethicsai" / "split" / "train.jsonl"))
    new = read("disc_public", "train")
    kosbi = [r for r in new if r["source"] == "kosbi"]
    ai = read("disc_aihub", "train")
    old = read("public", "train")
    parts = {
        "EthicsAI 학습 절반 ×2": eth + eth,
        "KoSBi 편견": take([r for r in kosbi if r["labels"][D]], 3000, rng),
        "KoSBi 정상": take([r for r in kosbi if is_clean(r)], 3000, rng),
        "KoMulti·HateScore": take([r for r in new if r["source"] != "kosbi"], 4000, rng),
        "기존 공개 유해": take([r for r in old if any(r["labels"])], 6000, rng),
        "기존 공개 정상": take([r for r in old if is_clean(r)], 6000, rng),
        "AI Hub 유해": take([r for r in ai if any(r["labels"])], 3000, rng),
        "AI Hub 정상": take([r for r in ai if is_clean(r)], 2000, rng),
        "합성 민원": take(read("train", "train"), 2000, rng),
        "합성 문장": take(read("train_sent", "train"), 3000, rng),
    }
    for k, v in parts.items():
        print(f"  {k:<20}{len(v):>8,}  차별 {sum(r['labels'][D] for r in v):,}")
    return [r for v in parts.values() for r in v]


def build_max(rng: random.Random) -> list[dict]:
    """12/12: 지금까지 모은 차별 데이터를 한꺼번에. v11 은 EthicsAI 를 배웠지만 집단을 말하기만 한 문장까지 차별로 봤으므로
    (KoSBi 엄격 정상 오탐 1.8% → 18%) 집단을 말하는 정상 문장을 크게 늘려 균형을 잡는다."""
    sp = config.DATA_DIR / "raw" / "ethicsai" / "split"
    ex = config.DATA_DIR / "disc_extra"
    eth = list(jsonl.read(sp / "train.jsonl"))
    asst = list(jsonl.read(sp / "train_assistant.jsonl"))
    new = read("disc_public", "train")
    kosbi = strict_kosbi([r for r in new if r["source"] == "kosbi"])
    ai = read("disc_aihub", "train")
    old = read("public", "train")
    parts = {
        "EthicsAI 학습 절반 ×2": eth + eth,
        "EthicsAI AI 답변(정상)": take(asst, 5000, rng),
        "KoBBQ 중립": list(jsonl.read(ex / "kobbq_train.jsonl")),
        "KoSBi 편견·차별": [r for r in kosbi if r["labels"][D] and r["mask"][D]],
        "KoSBi 정상": take([r for r in kosbi if is_clean(r)], 6000, rng),
        "성별 혐오 사전 문장": take(read("gender", "train"), 2000, rng),
        "KoMulti·HateScore": take([r for r in new if r["source"] != "kosbi"], 5000, rng),
        "기존 공개 유해": take([r for r in old if any(r["labels"])], 7000, rng),
        "기존 공개 정상": take([r for r in old if is_clean(r)], 7000, rng),
        "AI Hub 유해": take([r for r in ai if any(r["labels"])], 4000, rng),
        "AI Hub 정상": take([r for r in ai if is_clean(r)], 3000, rng),
        "합성 민원": take(read("train", "train"), 2000, rng),
        "합성 문장": take(read("train_sent", "train"), 3000, rng),
    }
    for k, v in parts.items():
        print(f"  {k:<20}{len(v):>8,}  차별 {sum(r['labels'][D] for r in v):,}")
    return [r for v in parts.values() for r in v]


def build_large2ai(rng: random.Random) -> list[dict]:
    """12/12: Kaggle large2(AI Hub 없이 KoSBi 엄격·EthicsAI 절반·KoBBQ·SQuARe 로 학습)에 AI Hub 를 더 가르친다.
    large → large_ai 때와 비슷한 크기(약 6만 2천, 1,955묶음)로, large2 가 새로 배운 데이터를 잊지 않게 같이 복습한다."""
    more = read("disc_more", "train")
    eth = [r for r in more if r["source"] == "ethicsai"]
    new = read("disc_public", "train")
    kosbi = strict_kosbi([r for r in new if r["source"] == "kosbi"])
    ai = read("disc_aihub", "train")
    old = read("public", "train")
    parts = {
        "AI Hub 유해": take([r for r in ai if any(r["labels"])], 16000, rng),
        "AI Hub 558 정상·비난": take([r for r in ai if is_clean(r) and r["source"] == "aihub558"], 5000, rng),
        "AI Hub 71833 정상": take([r for r in ai if is_clean(r) and r["source"] == "aihub71833"], 3000, rng),
        "EthicsAI 학습 절반 ×2": eth + eth,
        "EthicsAI AI 답변(정상)": take([r for r in more if r["source"] == "ethicsai_asst"], 3000, rng),
        "KoBBQ 중립": take([r for r in more if r["source"] == "kobbq"], 3000, rng),
        "SQuARe 질문·적절 답변": take([r for r in more if r["source"] in ("square_q", "square_r")], 3000, rng),
        "KoSBi 편견·차별": [r for r in kosbi if r["labels"][D] and r["mask"][D]],
        "KoSBi 정상": take([r for r in kosbi if is_clean(r)], 4000, rng),
        "성별 혐오 사전 문장": take(read("gender", "train"), 1000, rng),
        "KoMulti·HateScore": take([r for r in new if r["source"] != "kosbi"], 4000, rng),
        "기존 공개 유해": take([r for r in old if any(r["labels"])], 5000, rng),
        "기존 공개 정상": take([r for r in old if is_clean(r)], 5000, rng),
        "합성 민원": take(read("train", "train"), 2000, rng),
        "합성 문장": take(read("train_sent", "train"), 3000, rng),
    }
    for k, v in parts.items():
        print(f"  {k:<20}{len(v):>8,}  차별 {sum(r['labels'][D] for r in v):,}")
    return [r for v in parts.values() for r in v]


def build_valid(rng: random.Random) -> list[dict]:
    return (take(read("public", "valid"), 5000, rng) + take(read("disc_public", "valid"), 3000, rng)
            + take(read("disc_aihub", "valid"), 3000, rng) + read("train", "valid") + read("train_sent", "valid"))


def batches(rows: list[dict], size: int, rng: random.Random) -> list[list[int]]:
    """길이가 비슷한 문장끼리 묶어 빈칸 계산을 줄인다. 묶음 순서는 섞는다."""
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    out = []
    for i in range(0, len(idx), size * 50):
        chunk = sorted(idx[i:i + size * 50], key=lambda k: len(rows[k]["text"]))
        out += [chunk[j:j + size] for j in range(0, len(chunk), size)]
    rng.shuffle(out)
    return out


def keep_awake(on: bool) -> None:
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if on else 0x80000000)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="outputs/classifier_v5")
    ap.add_argument("--out", default="outputs/classifier_v7")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--recipe", choices=["disc", "gender", "large", "kosbi", "extra", "ethics", "max", "large2ai"], default="disc",
                    help="gender: 성별 혐오 사전 문장 + 복습 / large: 큰 모델에 AI Hub 짧게 / kosbi: KoSBi 정답 정리")
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "resume.pt"
    cfg = ClsConfig(max_len=a.max_len)
    random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(a.threads)
    keep_awake(True)

    rng = random.Random(42)
    print("[학습 데이터]")
    rows = {"gender": build_gender, "large": build_large, "kosbi": build_kosbi, "extra": build_extra,
            "ethics": build_ethics, "max": build_max, "large2ai": build_large2ai}.get(a.recipe, build_train)(rng)
    valid = build_valid(rng) + (read("gender", "valid") if a.recipe == "gender" else [])
    if a.limit:
        rows, valid = take(rows, a.limit, rng), take(valid, 300, rng)
    plan = batches(rows, a.batch, rng)
    print(f"  합계 {len(rows):,}  묶음 {len(plan):,}  valid {len(valid):,}  출처 {dict(Counter(r['source'] for r in rows))}")

    tok = AutoTokenizer.from_pretrained(ROOT / a.base)
    model = AutoModelForSequenceClassification.from_pretrained(ROOT / a.base, torch_dtype=torch.float32)
    no_decay = ("bias", "LayerNorm.weight")
    opt = torch.optim.AdamW([
        {"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)], "weight_decay": 0.01},
        {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)], "weight_decay": 0.0},
    ], lr=a.lr)
    sched = get_linear_schedule_with_warmup(opt, int(len(plan) * 0.05), len(plan))
    pw = torch.tensor(compute_pos_weight(rows, len(NAMES), cfg.max_pos_weight))
    print("[pos_weight]", {n: round(float(w), 2) for n, w in zip(NAMES, pw)})
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=pw, reduction="none")

    start = 0
    if ckpt.exists():
        st = torch.load(ckpt, weights_only=True)
        if st["n_plan"] != len(plan):
            raise SystemExit("저장된 중간 상태와 학습 데이터가 다릅니다. resume.pt 를 옮기고 다시 실행하세요.")
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        start = st["step"]
        print(f"[이어하기] {start}/{len(plan)} 부터")

    def save(step: int) -> None:
        tmp = ckpt.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step,
                    "n_plan": len(plan)}, tmp)
        os.replace(tmp, ckpt)

    def encode(rs: list[dict]):
        return tok([r["text"] for r in rs], truncation=True, max_length=a.max_len, padding=True, return_tensors="pt")

    model.train()
    t0, run = time.time(), 0.0
    for step in range(start, len(plan)):
        rs = [rows[k] for k in plan[step]]
        logits = model(**encode(rs)).logits
        mask = torch.tensor([r["mask"] for r in rs], dtype=torch.float)
        w = torch.tensor([row_weight(r, cfg) for r in rs], dtype=torch.float)
        y = torch.tensor([r["labels"] for r in rs], dtype=torch.float)
        loss = (bce(logits, y) * mask * w[:, None]).sum() / mask.sum().clamp(min=1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run += loss.item()
        done = step + 1
        if done % 50 == 0:
            per = (time.time() - t0) / (done - start)
            print(f"  {done}/{len(plan)}  loss {run / 50:.4f}  지난 {(time.time() - t0) / 60:.0f}분  "
                  f"남은 {per * (len(plan) - done) / 60:.0f}분")
            run = 0.0
        if done % a.save_every == 0:
            save(done)
    save(len(plan))

    @torch.no_grad()
    def predict(rs: list[dict]) -> list[list[float]]:
        model.eval()
        order = sorted(range(len(rs)), key=lambda k: len(rs[k]["text"]))
        probs: list = [None] * len(rs)
        for i in range(0, len(order), 64):
            ks = order[i:i + 64]
            for k, p in zip(ks, torch.sigmoid(model(**encode([rs[k] for k in ks])).logits).tolist()):
                probs[k] = p
        return probs

    probs = predict(valid)
    L, M = [r["labels"] for r in valid], [r["mask"] for r in valid]
    th = best_thresholds(probs, L, M, NAMES)
    idx = [k for k, r in enumerate(valid) if r.get("granularity") == "sentence"]
    if idx:  # train_classifier 와 같은 규칙: 문장 단위 valid 가 충분하면 그것으로
        st = best_thresholds([probs[k] for k in idx], [L[k] for k in idx], [M[k] for k in idx], NAMES)
        for i, n in enumerate(NAMES):
            if sum(1 for k in idx if M[k][i] and L[k][i]) >= cfg.min_sentence_pos:
                th[n] = st[n]
    model.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "thresholds.json").write_text(json.dumps(th, indent=1), encoding="utf-8")
    m = label_metrics(probs, L, M, NAMES, th)["all"]
    (out / "metrics.json").write_text(json.dumps({"args": vars(a), "thresholds": th, "valid": m}, ensure_ascii=False,
                                                 indent=1), encoding="utf-8")
    print("[thresholds]", th)
    print("[valid]", {n: round(v["f1"], 3) for n, v in m.items() if not n.startswith("_")})
    keep_awake(False)
    print("학습 끝")


if __name__ == "__main__":
    main()
