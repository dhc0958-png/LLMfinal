from cushion import public_extra as px
from cushion.public import DISC, OFF, PROF, SEX, Row, clean

ZERO = dict.fromkeys(px.KOMULTI_GROUP + ["profanity", "politics", "others"], 0)


def test_ethics_row():
    assert px.ethics_row("가", ["IMMORAL_NONE"], 0, "train").pos == set()
    r = px.ethics_row("가", ["CENSURE", "DISCRIMINATION"], 1.8, "train")
    assert {DISC, OFF} <= r.pos and SEX in r.known
    r = px.ethics_row("가", ["DISCRIMINATION"], 1.0, "train")  # 강도가 낮으면 모름
    assert DISC not in r.pos | r.known
    r = px.ethics_row("가", ["CENSURE"], 2.0, "train")  # 비난만: 차별 아님, 공격성은 모름
    assert not r.pos and DISC in r.known and OFF not in r.known
    assert DISC not in px.ethics_row("가", ["HATE"], 2.0, "train").known
    assert SEX in px.ethics_row("가", ["SEXUAL"], 1.6, "train").pos
    assert SEX not in px.ethics_row("가", ["SEXUAL"], 1.4, "train").known


def test_komulti_row():
    assert DISC in px.komulti_row({"comment": "가", "preference": 1, **ZERO, "gender": 1}, "train").pos
    assert DISC not in px.komulti_row({"comment": "가", "preference": 1, **ZERO, "others": 1}, "train").known
    r = px.komulti_row({"comment": "가", "preference": 2, **ZERO, "profanity": 1}, "train")
    assert PROF in r.pos and DISC in r.known - r.pos


def test_harm_row():
    base = {"문장": "가", "정상": "0", **dict.fromkeys(["모욕", "욕설", "성혐오", "직업", "정치성향"], "0")}
    assert px.harm_row(base, "train") is None
    assert DISC in px.harm_row({**base, "성혐오": "1"}, "train").pos
    assert DISC not in px.harm_row({**base, "직업": "2"}, "train").known
    assert px.harm_row({**base, "정상": "1"}, "train").pos == set()


def test_drop_overlap_keeps_eval_and_removes_leak():
    rows = [clean("안녕 하세요!", "a", "train"), clean("안녕하세요", "b", "test"), clean("시험 문장", "a", "train"),
            clean("이미 배운 문장", "a", "train"), clean("새 문장", "a", "train"),
            clean("다른 표시", "a", "train"), Row("다른  표시", "b", "train", {DISC}, {DISC})]
    out, why = px.drop_overlap(rows, {"eval": {px.loose("시험문장")}, "train": {px.loose("이미배운문장")}})
    assert [(r.text, r.split) for r in out] == [("안녕하세요", "test"), ("새 문장", "train")]
    assert why["차별 표시가 서로 다름"] == 2 and why["새 데이터끼리 겹침"] == 1
