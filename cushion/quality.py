"""생성 결과 자동 품질 검사 — 오픈 모델이든 Claude 든 같은 기준으로 걸러낸다.

정답이 틀린 학습 데이터는 모델을 망치므로, 의심스러우면 버리고 더 만든다.
각 함수는 문제가 없으면 None, 있으면 '버린 이유'를 돌려준다(리포트·발표용 통계).
"""
from __future__ import annotations

import json
import re

from . import config
from .evaluate import containment

FOREIGN = re.compile(r"[一-鿿぀-ヿ]")   # 한자·일본어 가나 (오픈 모델이 자주 섞음)
HANGUL = re.compile(r"[가-힣]")
LETTERS = re.compile(r"[A-Za-z가-힣一-鿿぀-ヿ]")
POLITE = re.compile(r"(요|니다|니까|세요|십시오|죠)[?.!~\"'”’)]*$")
BANMAL = re.compile(r"(냐|니|해|라|줘|거야|거다|다|지|어|아|고|네|군|래)[?.!~\"'”’)]*$")
# 요구사항(대상·내용)의 글자 바이그램 중 이 비율 이상이 본문에 있어야 '근거 있음'.
# 말을 바꿔 쓴 정상적인 요구는 통과시키고, 본문에 없는 지어낸 요구(≈0)만 걸러내는 수준.
GROUNDED = 0.3


def _profane_words(text: str) -> list[str]:
    return [w for w in list(config.lexicon("profanity")) + list(config.lexicon("intensifier")) if w in text]


def _hangul_ratio(text: str) -> float:
    letters = LETTERS.findall(text)
    return len(HANGUL.findall(text)) / len(letters) if letters else 0.0


def _sentence_endings(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def check_seed(c: dict) -> str | None:
    text = (c.get("text") or "").strip()
    if not 30 <= len(text) <= 800:
        return "길이"
    if FOREIGN.search(text):
        return "한자·가나 섞임"
    if _hangul_ratio(text) < 0.8:
        return "한국어 비율 낮음"
    if _profane_words(text):
        return "정상 민원에 욕설"
    reqs = c.get("requests") or []
    if not reqs or any(not (q.get("target") or "").strip() for q in reqs):
        return "요구사항 없음"
    # 요구사항 정답이 본문에 근거가 있어야 한다 (지어낸 요구 방지)
    for q in reqs:
        if max(containment(q.get("target", ""), text), containment(q.get("detail", ""), text)) < GROUNDED:
            return "요구사항이 본문에 없음"
    return None


def check_tone(original: str, rewritten: str, level: int, requests: list[dict]) -> str | None:
    new = (rewritten or "").strip()
    if not new:
        return "빈 결과"
    if FOREIGN.search(new):
        return "한자·가나 섞임"
    if not 0.5 <= len(new) / max(len(original), 1) <= 2.2:
        return "길이 차이 큼"
    if _profane_words(new):
        return "어조 단계에서 욕설 추가"  # 욕설은 정해진 문구로만 넣는다
    kept = [max(containment(q.get("target", ""), new), containment(q.get("detail", ""), new)) for q in requests]
    if kept and min(kept) < GROUNDED:
        return "요구사항 누락"
    ends = _sentence_endings(new)
    polite = sum(bool(POLITE.search(s)) for s in ends)
    banmal = sum(bool(BANMAL.search(s)) and not POLITE.search(s) for s in ends)
    if level == 2 and banmal == 0:
        return "무례 어조가 아님"
    if level == 1 and polite == 0:
        return "존댓말이 아님"
    return None


# 오픈 모델 출력에서 JSON 꺼내기 + 스키마 확인
THINK = re.compile(r"<think>.*?</think>", re.S)


def extract_json(text: str):
    """모델 출력에서 첫 번째 완전한 JSON 객체를 꺼낸다(코드블록·앞뒤 설명·생각 태그 허용)."""
    text = THINK.sub("", text or "")
    start = text.find("{")
    while start >= 0:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


def validate(data, schema: dict, path: str = "$") -> str | None:
    """간단한 JSON 스키마 확인 (object/array/string/integer, required, enum)."""
    t = schema.get("type")
    if t == "object":
        if not isinstance(data, dict):
            return f"{path}: 객체가 아님"
        for k in schema.get("required", []):
            if k not in data:
                return f"{path}.{k}: 없음"
        for k, sub in schema.get("properties", {}).items():
            if k in data:
                err = validate(data[k], sub, f"{path}.{k}")
                if err:
                    return err
    elif t == "array":
        if not isinstance(data, list):
            return f"{path}: 배열이 아님"
        for i, item in enumerate(data):
            err = validate(item, schema.get("items", {}), f"{path}[{i}]")
            if err:
                return err
    elif t == "string":
        if not isinstance(data, str):
            return f"{path}: 문자열이 아님"
        if "enum" in schema and data not in schema["enum"]:
            return f"{path}: 허용되지 않은 값 {data!r}"
    elif t == "integer":
        if not isinstance(data, int) or isinstance(data, bool):
            return f"{path}: 정수가 아님"
    return None


def schema_hint(schema: dict) -> str:
    """스키마를 사람이 읽는 JSON 뼈대로 (구조화 출력이 없는 오픈 모델용 지시문)."""
    def skel(s):
        t = s.get("type")
        if t == "object":
            return {k: skel(v) for k, v in s.get("properties", {}).items()}
        if t == "array":
            return [skel(s.get("items", {}))]
        if t == "integer":
            return 0
        if "enum" in s:
            return " | ".join(s["enum"])
        return "..."
    return json.dumps(skel(schema), ensure_ascii=False)
