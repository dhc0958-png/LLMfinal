"""성별 밖 집단(국적·인종, 지역, 나이, 종교, 성소수자, 외모, 장애) 비하어 규칙. 방식은 gender_rule 과 같다.

사전은 data/lexicon/groups.toml (비하어가 들어 있어 깃에 올리지 않는다). 파일이 없으면 아무것도 잡지 않는다.
- 낱말 앞이 글자·숫자면 안 잡고, 뒤에는 조사·'들'·'충' 같은 짧은 꼬리만 허용 (gender_rule.TAIL)
- 따옴표 안의 말은 인용으로 보고 안 잡는다
"""
from __future__ import annotations

import re
import tomllib
from functools import lru_cache

from cushion import config
from cushion.gender_rule import TAIL, _quoted


@lru_cache(maxsize=1)
def _patterns() -> dict[str, re.Pattern]:
    p = config.DATA_DIR / "lexicon" / "groups.toml"
    if not p.exists():
        return {}
    lex = tomllib.loads(p.read_text(encoding="utf-8"))
    out = {}
    for group, sec in lex.items():
        words = sorted(sec["words"], key=len, reverse=True)
        alt = "|".join(re.escape(w) for w in words)
        out[group] = re.compile(rf"(?<![가-힣A-Za-z0-9])(?:{alt}){TAIL}")
    return out


def hits(text: str, groups: set[str] | None = None) -> dict[str, list[str]]:
    """집단별 인용이 아닌 비하어."""
    res = {}
    for g, pat in _patterns().items():
        if groups is not None and g not in groups:
            continue
        found = [m.group(0) for m in pat.finditer(text) if not _quoted(text, m.start(), m.end())]
        if found:
            res[g] = found
    return res


def is_group_hate(text: str, groups: set[str] | None = None) -> bool:
    return bool(hits(text, groups))
