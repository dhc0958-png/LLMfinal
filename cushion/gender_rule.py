"""성별 비하어 사전 규칙: 애매하지 않은 남성·여성 비하어가 문장에 있으면 차별(DISCRIMINATION)로 본다.

사전은 data/lexicon/gender.toml (비하어가 들어 있어 깃에 올리지 않는다). 파일이 없으면 규칙은 아무것도 잡지 않는다.
오탐을 줄이려고
- 낱말 앞이 글자·숫자면 안 잡는다 (물걸레, 5개년)
- 낱말 뒤에는 조사·'들'·'충' 같은 짧은 꼬리만 허용한다 (한남동, 소추안, 걸레질은 안 잡음)
- 따옴표 안에 든 말은 인용으로 보고 안 잡는다 ("'김치녀' 같은 말 지워 주세요")
"""
from __future__ import annotations

import re
import tomllib
from functools import lru_cache

from cushion import config

# 비하어 뒤에 붙어도 되는 꼬리 (조사·복수·호칭 등)
TAIL = (r"(?:들|충|새끼들?|년들?|놈들?)?"
        r"(?:이|가|은|는|을|를|의|도|만|에게|한테|처럼|이랑|랑|아|야|이야|이냐|냐|이네|네|이다|다|이지|지|이라서|라서|이라니|라니|"
        r"이던데|던데|이면|면|이라고|라고|같은|같이|짓|스러운|스럽게|이나|나|이랑은|들아|아니냐|아님|임|인데|인가|인지|으로|로)?"
        r"(?![가-힣A-Za-z0-9])")
QUOTES = [("'", "'"), ("\"", "\""), ("‘", "’"), ("“", "”"), ("「", "」"), ("『", "』")]


@lru_cache(maxsize=1)
def _pattern() -> re.Pattern | None:
    p = config.DATA_DIR / "lexicon" / "gender.toml"
    if not p.exists():
        return None
    lex = tomllib.loads(p.read_text(encoding="utf-8"))
    words = [x.split("|")[0] for side in ("female", "male") for x in lex[side]["words"]]
    words = [w for w in words if w not in set(lex.get("rule_skip", {}).get("words", []))]
    words.sort(key=len, reverse=True)
    alt = "|".join(re.escape(w).replace(r"\ ", r"\s*") for w in words)
    return re.compile(rf"(?<![가-힣A-Za-z0-9])(?:{alt}){TAIL}")


def _quoted(text: str, a: int, b: int) -> bool:
    for o, c in QUOTES:
        i = text.rfind(o, 0, a)
        if i >= 0 and text.find(c, b) >= 0 and (o != c or text.count(o, 0, a) % 2 == 1):
            return True
    return False


def hits(text: str) -> list[str]:
    """인용이 아닌 비하어 목록."""
    pat = _pattern()
    if pat is None:
        return []
    return [m.group(0) for m in pat.finditer(text) if not _quoted(text, m.start(), m.end())]


def is_gender_hate(text: str) -> bool:
    return bool(hits(text))
