"""한국어 템플릿 렌더링(받침에 맞는 조사)과 유해 문구 주입(정답 위치 기록)."""
from __future__ import annotations

import random
import re
from dataclasses import dataclass

_HANGUL_FIRST, _HANGUL_LAST = 0xAC00, 0xD7A3
# 숫자를 한국어로 읽을 때 받침이 있는 것: 0(영) 1(일) 3(삼) 6(육) 7(칠) 8(팔)
_DIGITS_WITH_BATCHIM = set("013678")


def has_batchim(word: str) -> bool:
    """단어 마지막 글자에 받침이 있는지. 한글이 아니면 숫자 읽기 규칙을 쓰고, 그 외는 받침 없음으로 본다."""
    for ch in reversed(word.strip()):
        code = ord(ch)
        if _HANGUL_FIRST <= code <= _HANGUL_LAST:
            return (code - _HANGUL_FIRST) % 28 != 0
        if ch.isdigit():
            return ch in _DIGITS_WITH_BATCHIM
        if ch.isalpha():
            return False
    return False


# {key} 또는 {key:받침있을때/받침없을때}
_PLACEHOLDER = re.compile(r"\{(\w+)(?::([^{}/]*)/([^{}]*))?\}")


def render(template: str, values: dict[str, str]) -> str:
    def sub(m: re.Match) -> str:
        key, with_b, without_b = m.group(1), m.group(2), m.group(3)
        if key not in values:
            raise KeyError(f"템플릿 자리표시자 '{key}'에 넣을 값이 없습니다: {template}")
        val = values[key]
        if with_b is None:
            return val
        return val + (with_b if has_batchim(val) else without_b)

    return _PLACEHOLDER.sub(sub, template)


# 문장 끝(마침표·물음표·느낌표·말줄임 + 닫는 따옴표 + 공백) 또는 줄바꿈
_SENTENCE_END = re.compile(r"[.!?。…~]+[\"'”’)]*\s*|\n+")


def insertion_points(text: str) -> list[int]:
    """문구를 끼워 넣을 수 있는 위치: 맨 앞, 맨 뒤, 각 문장이 끝난 직후."""
    points = {0, len(text)}
    for m in _SENTENCE_END.finditer(text):
        points.add(m.end())
    return sorted(points)


@dataclass
class Injection:
    phrase: str
    label: str
    source: str  # 어떤 템플릿/사전에서 왔는지 (분석용)


def inject_phrases(text: str, injections: list[Injection], rng: random.Random) -> tuple[str, list[dict]]:
    """문장 경계에 문구를 끼워 넣고, 결과 문자열에서 각 문구의 [start, end) 위치를 돌려준다."""
    if not injections:
        return text, []

    points = insertion_points(text)
    if len(points) >= len(injections):
        chosen = rng.sample(points, len(injections))
    else:
        chosen = [rng.choice(points) for _ in injections]
    pairs = sorted(zip(chosen, injections), key=lambda x: x[0])

    out: list[str] = []
    pos = 0
    spans: list[dict] = []

    def emit(s: str) -> None:
        nonlocal pos
        if s:
            out.append(s)
            pos += len(s)

    def last_char() -> str:
        return out[-1][-1] if out else ""

    cursor = 0
    for point, inj in pairs:
        emit(text[cursor:point])
        cursor = point
        if last_char() and not last_char().isspace():
            emit(" ")
        start = pos
        emit(inj.phrase)
        spans.append({"start": start, "end": pos, "label": inj.label, "source": inj.source, "text": inj.phrase})
        nxt = text[point:point + 1]
        if nxt and not nxt.isspace():
            emit(" ")
    emit(text[cursor:])
    return "".join(out), spans
