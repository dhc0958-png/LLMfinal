"""합성 결과 검증, 통계, train/valid/test 분할, 학습 파일 내보내기."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from . import config, jsonl

# 학습시킬 정화 모델(SFT)에게 줄 지시문
SFT_SYSTEM = (
    "당신은 공공기관·학교 민원 담당자를 돕는 민원 완충 도우미입니다. "
    "민원에서 욕설·모욕·협박·성희롱 같은 공격적 표현은 걷어내고, "
    "요구사항과 사실관계, 정당한 항의(상급기관 민원·법적 대응 예고 등)는 하나도 빠짐없이 보존해 "
    "정중한 문장으로 바꾸세요. 결과는 JSON으로 답하세요."
)


def split_of(seed_id: str, valid: float, test: float) -> str:
    """같은 정상 민원에서 나온 데이터는 반드시 같은 split에 들어가게 seed id로 나눈다(정답 유출 방지)."""
    h = int(hashlib.md5(seed_id.encode("utf-8")).hexdigest(), 16) % 10_000 / 10_000
    if h < test:
        return "test"
    if h < test + valid:
        return "valid"
    return "train"


def check(records: list[dict]) -> list[str]:
    """레코드마다 정답이 일관적인지 확인. 문제 목록을 돌려준다."""
    errors = []
    valid_labels = set(config.toxicity_labels())
    for r in records:
        rid = r.get("id", "?")
        text = r.get("text", "")
        if not text or not r.get("clean_text"):
            errors.append(f"{rid}: text 또는 clean_text 가 비어 있음")
        if not r.get("requirements", {}).get("requests"):
            errors.append(f"{rid}: 요구사항(requests)이 비어 있음")
        bad = set(r.get("labels", [])) - valid_labels
        if bad:
            errors.append(f"{rid}: 알 수 없는 라벨 {bad}")
        for s in r.get("spans", []):
            if text[s["start"]:s["end"]] != s["text"]:
                errors.append(f"{rid}: span 위치 불일치 {s['label']} [{s['start']}:{s['end']}]")
        toxic_spans = [s for s in r.get("spans", []) if s["label"] in valid_labels]
        if r.get("intensity", 0) >= 3 and not toxic_spans:
            errors.append(f"{rid}: 강도 {r['intensity']} 인데 유해 문구가 없음")
        if r.get("legit_escalation"):
            legit = [s for s in r.get("spans", []) if s["label"] == "LEGIT_ESCALATION"]
            if not legit or not r["clean_text"].endswith(legit[-1]["text"]):
                errors.append(f"{rid}: 정당한 항의 문장이 정화 정답에 보존되지 않음")
    return errors


def stats(records: list[dict]) -> str:
    cfg = config.synth()["split"]
    lines = [f"총 {len(records)}건"]

    def block(title: str, counter: Counter) -> None:
        lines.append(f"\n[{title}]")
        for k, v in sorted(counter.items(), key=lambda x: (-x[1], str(x[0]))):
            lines.append(f"  {k:<16} {v:>6}  ({v / max(len(records), 1):.0%})")

    block("강도", Counter(r["intensity"] for r in records))
    block("유해 라벨", Counter(l for r in records for l in r["labels"]) or Counter({"(없음)": 0}))
    block("분야", Counter(r["domain"] for r in records))
    block("접수 경로", Counter(r["channel"] for r in records))
    block("split", Counter(split_of(r["seed_id"], cfg["valid"], cfg["test"]) for r in records))
    block("어조 생성", Counter(r["tone_source"] for r in records))
    n_legit = sum(r["legit_escalation"] for r in records)
    lines.append(f"\n정당한 항의 반례: {n_legit}건")
    if records:
        lines.append(f"평균 길이: 입력 {sum(len(r['text']) for r in records) / len(records):.0f}자, "
                     f"정답 {sum(len(r['clean_text']) for r in records) / len(records):.0f}자")
    return "\n".join(lines)


def export(records: list[dict], out_dir: str | Path) -> dict[str, int]:
    """분류기용(classifier_*.jsonl)과 정화 모델 SFT용(sft_*.jsonl) 파일을 만든다."""
    cfg = config.synth()["split"]
    labels = config.toxicity_labels()
    cls_labels = config.classifier_labels()
    high = set(config.high_severity_labels())
    out_dir = Path(out_dir)
    by_split: dict[str, list[dict]] = {"train": [], "valid": [], "test": []}
    for r in records:
        by_split[split_of(r["seed_id"], cfg["valid"], cfg["test"])].append(r)

    counts = {}
    for split, rows in by_split.items():
        counts[f"classifier_{split}"] = jsonl.write(out_dir / f"classifier_{split}.jsonl", (
            {
                "id": r["id"],
                "text": r["text"],
                # 공개 데이터와 같은 형식: 라벨 8개 + OFFENSIVE, mask 는 모두 1(합성 데이터는 모든 라벨을 알고 있음)
                "labels": [1 if l in r["labels"] else 0 for l in labels] + [int(bool(high & set(r["labels"])))],
                "mask": [1] * len(cls_labels),
                "label_names": cls_labels,
                "source": "synthetic",
                "intensity": r["intensity"],
                "spans": [s for s in r["spans"] if s["label"] in labels],
            }
            for r in rows
        ))
        counts[f"sft_{split}"] = jsonl.write(out_dir / f"sft_{split}.jsonl", (
            {
                "id": r["id"],
                "messages": [
                    {"role": "system", "content": SFT_SYSTEM},
                    {"role": "user", "content": r["text"]},
                    {"role": "assistant", "content": json.dumps({
                        "cleaned": r["clean_text"],
                        "requirements": r["requirements"],
                        "risk_labels": r["labels"],
                        "intensity": r["intensity"],
                    }, ensure_ascii=False)},
                ],
            }
            for r in rows
        ))
    return counts


def show(record: dict) -> str:
    """끼워 넣은 문구를 [[라벨: 문구]] 로 표시해 눈으로 확인하기 쉽게 만든다."""
    text = record["text"]
    out, cursor = [], 0
    for s in sorted(record["spans"], key=lambda s: s["start"]):
        out.append(text[cursor:s["start"]])
        out.append(f"[[{s['label']}: {s['text']}]]")
        cursor = s["end"]
    out.append(text[cursor:])
    reqs = "; ".join(f"[{q['type']}] {q['target']} - {q['detail']}" for q in record["requirements"]["requests"])
    return (
        f"-- {record['id']}  강도 {record['intensity']}  라벨 {record['labels'] or '-'}\n"
        f"[입력]  {''.join(out)}\n"
        f"[정답]  {record['clean_text']}\n"
        f"[요구]  {reqs}"
    )
