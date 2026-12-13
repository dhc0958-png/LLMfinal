"""유해성 다중 라벨 분류기 학습 (Colab GPU에서 실행, CPU에서는 작은 모델로 시험만).

  python -m cushion.train_classifier --model beomi/KcELECTRA-base-v2022 --epochs 2

데이터: data/public/classifier_*.jsonl (공개 데이터 통합) + data/train/classifier_*.jsonl (합성 민원, 있으면)
핵심 기법
  - 마스크 BCE: 행마다 '모르는 라벨'(mask=0)은 손실에서 뺀다 → 여러 데이터셋을 라벨 체계가 달라도 함께 학습
  - 라벨별 pos_weight: 드문 라벨(협박·스토킹 등)을 놓치지 않게 양성 손실에 가중치
  - 출처별 가중치: 합성 민원(우리 도메인) 데이터에 더 큰 가중치
  - 라벨별 임계값: valid 에서 F1 이 가장 높은 임계값을 골라 test 에 적용
"""
from __future__ import annotations

import json
import random
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import config, jsonl


@dataclass
class ClsConfig:
    model_name: str = "beomi/KcELECTRA-base-v2022"  # 뉴스 댓글로 사전학습된 한국어 모델 → 구어·욕설에 강함
    data_dirs: list[str] = field(default_factory=lambda: [str(config.DATA_DIR / "public"),
                                                          str(config.DATA_DIR / "train"),
                                                          str(config.DATA_DIR / "train_sent")])  # 문장 단위 합성 (v4)
    sentence_thresholds: bool = True  # 문장 단위 valid 가 충분한 라벨은 그 문장들로 임계값을 고름 (안전장치가 문장에 쓰므로)
    min_sentence_pos: int = 8
    out_dir: str = str(config.ROOT / "outputs" / "classifier")
    max_len: int = 128
    batch_size: int = 64
    eval_batch_size: int = 256
    lr: float = 3e-5
    weight_decay: float = 0.01
    epochs: int = 2
    warmup_ratio: float = 0.06
    synthetic_weight: float = 3.0   # 합성 민원 데이터 손실 가중치
    domain_job_weight: float = 2.0  # 공무원·교사 대상 공개 데이터 가중치
    max_pos_weight: float = 20.0
    max_train_rows: int | None = None  # 시험 실행용
    max_eval_rows: int | None = None
    seed: int = 42
    num_workers: int = 2


def load_split(cfg: ClsConfig, split: str, limit: int | None) -> list[dict]:
    rows = []
    n = len(config.classifier_labels())
    for d in cfg.data_dirs:
        p = Path(d) / f"classifier_{split}.jsonl"
        if p.exists():
            part = list(jsonl.read(p))
            if part and (len(part[0]["labels"]) != n or "mask" not in part[0]):
                raise ValueError(f"{p} 는 예전 형식입니다(라벨 {len(part[0]['labels'])}개). "
                                 "`python -m cushion.pipeline export` 또는 `python -m cushion.public` 을 다시 실행하세요.")
            rows += part
    random.Random(cfg.seed).shuffle(rows)
    return rows[:limit] if limit else rows


def row_weight(r: dict, cfg: ClsConfig) -> float:
    if r.get("source") == "synthetic":
        return cfg.synthetic_weight
    if r.get("meta", {}).get("domain_job"):
        return cfg.domain_job_weight
    return 1.0


def compute_pos_weight(rows: list[dict], n_labels: int, cap: float) -> list[float]:
    pos, known = [0] * n_labels, [0] * n_labels
    for r in rows:
        for i in range(n_labels):
            known[i] += r["mask"][i]
            pos[i] += r["labels"][i] * r["mask"][i]
    return [min(cap, (known[i] - pos[i]) / pos[i]) if pos[i] else 1.0 for i in range(n_labels)]


def best_thresholds(probs, labels, masks, names) -> dict[str, float]:
    """라벨마다 valid F1 이 최대가 되는 임계값."""
    out = {}
    for i, n in enumerate(names):
        pairs = [(p[i], y[i]) for p, y, m in zip(probs, labels, masks) if m[i]]
        if not any(y for _, y in pairs):
            out[n] = 0.5
            continue
        best_f1, best_t = -1.0, 0.5
        for t in [x / 100 for x in range(5, 96, 5)]:
            tp = sum(1 for p, y in pairs if p >= t and y)
            fp = sum(1 for p, y in pairs if p >= t and not y)
            fn = sum(1 for p, y in pairs if p < t and y)
            f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
            if f1 > best_f1:
                best_f1, best_t = f1, t
        out[n] = best_t
    return out


def label_metrics(probs, labels, masks, names, thresholds, groups=None) -> dict:
    """라벨별(그리고 groups 가 있으면 그룹별) precision/recall/F1. 정답을 아는 행만 센다."""
    def calc(idx):
        res = {}
        for i, n in enumerate(names):
            tp = fp = fn = support = 0
            for k in idx:
                if not masks[k][i]:
                    continue
                pred = probs[k][i] >= thresholds[n]
                y = labels[k][i]
                support += y
                tp += pred and y
                fp += pred and not y
                fn += (not pred) and y
            if support == 0 and fp == 0:
                continue
            p = tp / (tp + fp) if tp + fp else 0.0
            r = tp / (tp + fn) if tp + fn else 0.0
            res[n] = {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0, "support": support}
        f1s = [v["f1"] for v in res.values() if v["support"]]
        res["_macro_f1"] = sum(f1s) / len(f1s) if f1s else 0.0
        return res

    out = {"all": calc(range(len(probs)))}
    if groups:
        by = defaultdict(list)
        for k, g in enumerate(groups):
            by[g].append(k)
        for g, idx in sorted(by.items()):
            out[g] = calc(idx)
    return out


def train(cfg: ClsConfig) -> dict:
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    names = config.classifier_labels()
    n_labels = len(names)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = load_split(cfg, "train", cfg.max_train_rows)
    valid_rows = load_split(cfg, "valid", cfg.max_eval_rows)
    test_rows = load_split(cfg, "test", cfg.max_eval_rows)
    print(f"[데이터] train {len(train_rows):,} / valid {len(valid_rows):,} / test {len(test_rows):,}  ({device})")

    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name, num_labels=n_labels, problem_type="multi_label_classification",
        id2label=dict(enumerate(names)), label2id={n: i for i, n in enumerate(names)},
        ignore_mismatched_sizes=True,  # 다른 라벨 수의 분류 헤드가 이미 달린 모델이어도 새 헤드로 교체
    ).to(device)

    def collate(batch):
        enc = tok([r["text"] for r in batch], truncation=True, max_length=cfg.max_len, padding=True,
                  return_tensors="pt")
        enc["labels"] = torch.tensor([r["labels"] for r in batch], dtype=torch.float)
        enc["mask"] = torch.tensor([r["mask"] for r in batch], dtype=torch.float)
        enc["weight"] = torch.tensor([row_weight(r, cfg) for r in batch], dtype=torch.float)
        return enc

    train_dl = DataLoader(train_rows, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate,
                          num_workers=cfg.num_workers if device == "cuda" else 0)
    pos_weight = torch.tensor(compute_pos_weight(train_rows, n_labels, cfg.max_pos_weight), device=device)
    print("[pos_weight]", {n: round(float(w), 2) for n, w in zip(names, pos_weight)})

    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    params = [
        {"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)],
         "weight_decay": cfg.weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(params, lr=cfg.lr)
    total = max(1, len(train_dl) * cfg.epochs)
    sched = get_linear_schedule_with_warmup(opt, int(total * cfg.warmup_ratio), total)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")

    @torch.no_grad()
    def predict_rows(rows):
        model.eval()
        probs = []
        dl = DataLoader(rows, batch_size=cfg.eval_batch_size, collate_fn=collate)
        for b in dl:
            with torch.autocast(device_type=device, enabled=use_amp):
                logits = model(input_ids=b["input_ids"].to(device), attention_mask=b["attention_mask"].to(device), return_dict=True).logits
            probs += torch.sigmoid(logits.float()).cpu().tolist()
        model.train()
        return probs

    best_score, history, step = -1.0, [], 0
    model.train()
    for epoch in range(cfg.epochs):
        t0, running = time.time(), 0.0
        for b in train_dl:
            with torch.autocast(device_type=device, enabled=use_amp):
                logits = model(input_ids=b["input_ids"].to(device), attention_mask=b["attention_mask"].to(device), return_dict=True).logits
            mask, w = b["mask"].to(device), b["weight"].to(device)
            loss_mat = bce(logits.float(), b["labels"].to(device)) * mask * w[:, None]
            loss = loss_mat.sum() / mask.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            running += loss.item()
            if step % 200 == 0:
                print(f"  epoch {epoch + 1} step {step}/{total} loss {running / 200:.4f} ({time.time() - t0:.0f}s)")
                running = 0.0

        probs = predict_rows(valid_rows)
        thresholds = best_thresholds(probs, [r["labels"] for r in valid_rows], [r["mask"] for r in valid_rows], names)
        if cfg.sentence_thresholds:
            idx = [k for k, r in enumerate(valid_rows) if r.get("granularity") == "sentence"]
            if idx:
                st = best_thresholds([probs[k] for k in idx], [valid_rows[k]["labels"] for k in idx],
                                     [valid_rows[k]["mask"] for k in idx], names)
                for i, n in enumerate(names):
                    npos = sum(1 for k in idx if valid_rows[k]["mask"][i] and valid_rows[k]["labels"][i])
                    if npos >= cfg.min_sentence_pos:
                        thresholds[n] = st[n]
                print("[thresholds]", thresholds)
        m = label_metrics(probs, [r["labels"] for r in valid_rows], [r["mask"] for r in valid_rows], names, thresholds)
        score = m["all"]["_macro_f1"]
        history.append({"epoch": epoch + 1, "valid_macro_f1": score})
        print(f"[epoch {epoch + 1}] valid macro-F1 {score:.4f}")
        if score > best_score:
            best_score = score
            model.save_pretrained(out_dir)
            tok.save_pretrained(out_dir)
            (out_dir / "thresholds.json").write_text(json.dumps(thresholds, indent=1), encoding="utf-8")

    # 가장 좋았던 체크포인트로 test 평가
    model = AutoModelForSequenceClassification.from_pretrained(out_dir).to(device)
    thresholds = json.loads((out_dir / "thresholds.json").read_text(encoding="utf-8"))
    probs = predict_rows(test_rows)
    test_metrics = label_metrics(probs, [r["labels"] for r in test_rows], [r["mask"] for r in test_rows], names,
                                 thresholds, groups=[r.get("source", "?") for r in test_rows])
    result = {"config": asdict(cfg), "history": history, "thresholds": thresholds, "test": test_metrics}
    (out_dir / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(format_metrics(test_metrics))
    return result


def format_metrics(test_metrics: dict) -> str:
    lines = ["[test] 라벨별 F1 (support)"]
    for n, v in test_metrics["all"].items():
        if not n.startswith("_"):
            lines.append(f"  {n:<16} P {v['precision']:.3f}  R {v['recall']:.3f}  F1 {v['f1']:.3f}  ({v['support']})")
    lines.append(f"  macro-F1 {test_metrics['all']['_macro_f1']:.4f}")
    lines.append("[test] 출처별 macro-F1")
    for g, v in test_metrics.items():
        if g != "all":
            lines.append(f"  {g:<12} {v['_macro_f1']:.4f}")
    return "\n".join(lines)


class Classifier:
    """학습된 분류기로 예측 (데모·DPO 점수 계산용)."""

    def __init__(self, model_dir: str | Path, device: str | None = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.parts = None
        hybrid = Path(model_dir) / "hybrid.json"
        if hybrid.exists():
            # 두 분류기 합치기: base_labels 는 base 분류기 점수·임계값, 나머지는 risk 분류기 점수·임계값
            from . import config as _config

            h = json.loads(hybrid.read_text(encoding="utf-8"))
            base, risk = (Classifier(_config.ROOT / h[k], device) for k in ("base", "risk"))
            self.parts, self.base_labels = (base, risk), set(h["base_labels"])
            self.names = risk.names
            self.thresholds = {n: (base if n in self.base_labels else risk).thresholds.get(n, 0.5) for n in self.names}
            return
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device).eval()
        self.thresholds = json.loads((Path(model_dir) / "thresholds.json").read_text(encoding="utf-8"))
        self.names = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]

    def scores(self, texts: list[str], max_len: int = 128) -> list[dict[str, float]]:
        if self.parts:
            base, risk = (p.scores(texts, max_len) for p in self.parts)
            return [{n: (b if n in self.base_labels else r)[n] for n in self.names} for b, r in zip(base, risk)]
        with self.torch.no_grad():
            enc = self.tok(texts, truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(self.device)
            probs = self.torch.sigmoid(self.model(**enc, return_dict=True).logits).cpu().tolist()
        return [dict(zip(self.names, p)) for p in probs]

    def labels(self, texts: list[str]) -> list[list[str]]:
        return [[n for n, p in s.items() if p >= self.thresholds.get(n, 0.5)] for s in self.scores(texts)]


def main() -> None:
    from .argutil import parse_into

    train(parse_into(ClsConfig, "유해성 분류기 학습"))


if __name__ == "__main__":
    main()
