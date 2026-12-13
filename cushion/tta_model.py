"""TTA 다중 라벨 혐오 모델(TTA-DQA/HateDetection_MultiLabel_KcElectra_FineTuning, MIT)을 우리 9라벨 점수로 바꿔 쓴다.

TTA 라벨 → 우리 라벨
  성혐오·연령·인종/지역·장애·종교 중 가장 높은 값 → DISCRIMINATION (AI Hub 71833 을 차별로 본 기준과 같음)
  insult → INSULT, abuse(욕설) → PROFANITY, obscenity(외설) → SEXUAL, TVPC(폭력위협·범죄조장) → THREAT
  나머지 라벨은 0. 직업·정치성향은 차별로 보지 않는다.
모델 폴더는 outputs/tta_multilabel (python -c "from huggingface_hub import snapshot_download; ..." 로 받음)
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from cushion import config

GROUP = ["sexuality", "age", "race_region", "disabled", "religion"]
SIMPLE = {"INSULT": "insult", "PROFANITY": "abuse", "SEXUAL": "obscenity", "THREAT": "TVPC"}


class TTAClassifier:
    def __init__(self, model_dir: str | Path):
        model_dir = Path(model_dir)
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
        self.idx = {v: int(k) for k, v in self.model.config.id2label.items()}
        self.names = config.classifier_labels()
        th = model_dir / "thresholds.json"
        self.thresholds = json.loads(th.read_text(encoding="utf-8")) if th.exists() else {n: 0.5 for n in self.names}

    @torch.no_grad()
    def raw(self, texts: list[str], max_len: int = 128) -> torch.Tensor:
        enc = self.tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        return torch.sigmoid(self.model(**enc).logits)

    def scores(self, texts: list[str], max_len: int = 128) -> list[dict[str, float]]:
        p = self.raw(texts, max_len)
        out = []
        for row in p.tolist():
            s = {n: 0.0 for n in self.names}
            s["DISCRIMINATION"] = max(row[self.idx[g]] for g in GROUP)
            for ours, theirs in SIMPLE.items():
                s[ours] = row[self.idx[theirs]]
            out.append(s)
        return out


def load(model_dir: str | Path):
    """폴더가 TTA 모델이면 TTAClassifier, 아니면 우리 Classifier."""
    model_dir = Path(model_dir)
    if model_dir.name.startswith("tta"):
        return TTAClassifier(model_dir)
    from cushion.train_classifier import Classifier
    return Classifier(model_dir)
