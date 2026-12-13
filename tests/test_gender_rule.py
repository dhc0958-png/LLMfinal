"""성별 비하어 규칙의 경계 처리. 사전 파일 대신 작은 가짜 사전을 쓴다."""
import re

import pytest

from cushion import gender_rule


@pytest.fixture(autouse=True)
def fake_lexicon(monkeypatch):
    words = ["한남", "걸레", "개년", "김치녀", "틀딱 한남"]
    alt = "|".join(re.escape(w).replace(r"\ ", r"\s*") for w in sorted(words, key=len, reverse=True))
    pat = re.compile(rf"(?<![가-힣A-Za-z0-9])(?:{alt}){gender_rule.TAIL}")
    monkeypatch.setattr(gender_rule, "_pattern", lambda: pat)


@pytest.mark.parametrize("text", ["한남들은 다 그래요", "김치녀가 일을 하니까", "틀딱 한남 직원 바꿔요", "이 걸레 같은 사람"])
def test_hits(text):
    assert gender_rule.is_gender_hate(text)


@pytest.mark.parametrize("text", ["한남동 주민센터에 갔어요", "물걸레 청소 부탁해요", "걸레질 좀 해 주세요", "5개년 계획을 세웠어요",
                                  "'김치녀' 같은 말은 지워 주세요", "“한남”이라는 표현을 쓰지 마세요"])
def test_no_hits(text):
    assert not gender_rule.is_gender_hate(text)
