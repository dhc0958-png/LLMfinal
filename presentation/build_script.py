"""민원 쿠션 발표 대본 (Word) 만들기 + 발표 시간 계산.

  python presentation/build_script.py     # → presentation/민원쿠션_발표대본.docx

슬라이드 글·숫자가 바뀌면 여기 대본도 같은 턴에 고친다(PPT_양식_프롬프트.md 1번).
'OO' 는 Colab 학습·생성 결과가 나오면 채울 자리.
시간 계산: 1분에 280음절로 말한다고 가정 (한글 1음절, 숫자 1자 1.2음절, 영문 1자 0.5음절로 셈).
"""
from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_LINE_SPACING
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

OUT = Path(__file__).resolve().parent / "민원쿠션_발표대본.docx"
LIMIT_SEC = 10 * 60
RATE = 280            # 음절/분
DEMO_ACTION_SEC = 40  # 데모에서 말 없이 클릭·입력하고 생성을 기다리는 시간
DEMO_SLIDE = 9        # 데모 장 번호
FONT = "맑은 고딕"
GRAY = RGBColor(0x76, 0x76, 0x76)
NAVY = RGBColor(0x1F, 0x4E, 0x79)

# (장 번호, 장 제목, 대본 문단들). '(…)' 로 시작하는 문단은 화면 동작 안내 — 시간 계산에서 뺀다.
SCRIPT = [
    (1, "표지", [
        "안녕하세요, 20221278 최동환입니다. 제가 발표할 주제는 '민원 쿠션'입니다. 악성 민원에서 공격성은 걸러내고, "
        "민원인이 원하는 요구는 그대로 살려서 담당자에게 전달하는 작은 언어 모델입니다.",
    ]),
    (2, "문제: 탐지만으로는 담당자를 지킬 수 없다", [
        "먼저 문제입니다. 올해 6월 행정안전부와 국민권익위원회는 악성 민원을 담당자 개인이 아니라 기관이 책임지고 "
        "대응하겠다고 발표했고, 욕설과 협박을 찾아내는 AI도 도입하겠다고 했습니다.",
        "그런데 탐지만으로는 부족합니다. 왼쪽 민원에는 공사 작업 시간을 확인해 달라는 정당한 요구가 있지만, 주황색으로 "
        "표시한 것처럼 '구청에 찾아가서 가만 안 둔다'는 위협이 섞여 있습니다. 위험하다는 표시가 붙어도, 담당자는 결국 "
        "이 위협 문장까지 그대로 읽으면서 그 안에서 요구를 찾아 응대해야 합니다. 그렇다고 민원을 통째로 막으면 정당한 "
        "요구까지 묻힙니다.",
        "그래서 저는 오른쪽처럼 위협은 걷어내고, 요구는 정중한 문장과 요구 카드로 바꿔 전달하고, 협박이 있으면 관리자에게 "
        "알리는 것을 목표로 했습니다. 이번 발표의 질문은 하나입니다. 공격성만 걷어내고 요구는 그대로 살릴 수 있을까요?",
    ]),
    (3, "기준: 공격은 걷어내고, 정당한 항의는 남긴다", [
        "먼저 무엇을 지울지 기준을 정했습니다. 강도는 0부터 4까지 다섯 단계입니다. 0은 정중한 민원, 1은 매우 화났지만 "
        "정당한 항의로, 둘 다 그대로 둡니다. 2는 반말이나 비꼼 같은 무례라서 말투만 고칩니다. 3의 욕설, 모욕, 차별은 "
        "걷어내고, 4의 협박, 스토킹, 성희롱은 걷어낸 뒤 관리자에게 바로 알립니다.",
        "반대로 오른쪽 표현은 아무리 강해도 지우지 않습니다. 국민신문고나 감사 청구, 법적 대응이나 언론 제보 예고, 같은 "
        "요구의 반복은 민원인의 정당한 권리이기 때문입니다. 그래서 이런 문장은 정화 정답에도 그대로 남겨서 학습시켰습니다. "
        "이 서비스는 민원인을 검열하는 도구가 아니라 담당자를 보호하는 도구입니다.",
    ]),
    (4, "데이터: 공개 데이터의 빈칸을 합성 민원으로 채움", [
        "데이터는 공개된 한국어 혐오표현 데이터 9종을 모아 중복을 빼고 39.1만 문장을 확보했습니다. 이 중에는 공무원과 "
        "교사를 겨냥한 실제 댓글 1,264건도 있습니다.",
        "그런데 이 데이터를 제 라벨로 바꿔 세어 보니 큰 빈칸이 있었습니다. 왼쪽 그래프처럼 욕설과 모욕, 차별은 수만 건인데, "
        "협박, 부당 압박, 스토킹, 무례는 0건이었습니다. 민원에서 가장 위험한 유형을 공개 데이터로는 배울 수 없었던 겁니다. "
        "또 데이터셋마다 표시한 라벨이 달라서, 표시하지 않은 라벨은 0이라고 가르치지 않고 학습에서 빼는 마스크 방식을 "
        "썼습니다.",
        "이 빈칸은 합성 민원으로 채웠고, 정상 민원 1,530건에서 학습 예시 6,746개를 만들었습니다.",
    ]),
    (5, "방법: 정상 민원에서 거꾸로 만드는 악성 민원", [
        "합성은 거꾸로 했습니다. 보통은 악성 민원을 모아서 사람이 정답을 붙이지만, 저는 정상 민원에서 출발했습니다.",
        "먼저 오픈 모델이 정상 민원과 요구사항 정답을 함께 만듭니다. 다음으로 같은 민원을 화난 말투와 무례한 말투로만 다시 "
        "쓰게 하고, 마지막으로 욕설이나 협박 문구를 문장 사이에 끼워 넣으면서 위치를 기록합니다. 그러면 오른쪽처럼 민원 "
        "1건에서 강도별 버전이 여러 개 나오고, 출발한 정상 민원이 그대로 정화 정답이 됩니다. 정답을 알고 출발하니 요구가 "
        "살아 있는지도 자동으로 채점할 수 있습니다.",
        "오픈 모델은 실수가 잦아서, 요구를 지어내거나 빠뜨리거나 말투가 지시와 다른 결과는 자동 검사로 버리고 다시 "
        "만들었습니다. 처음 쓴 Qwen 모델은 무례한 말투를 잘 만들지 못했는데, 한국어 모델 Kanana로 바꿔서 통과율을 "
        "98.8퍼센트까지 올렸습니다.",
    ]),
    (6, "모델: 역할을 나눈 두 개의 작은 모델", [
        "모델은 역할에 따라 두 개로 나눴습니다. 첫째, 유해성 분류기는 한국어 댓글로 사전학습된 KcELECTRA로, 위험 유형 "
        "8가지와 공격 여부를 한 번에 판정합니다.",
        "둘째, 정화 모델은 Qwen2.5 3B를 4비트로 줄여 LoRA로 미세조정하는 QLoRA 방식이라, 무료 Kaggle GPU 한 장으로 "
        "학습할 수 있었습니다. 악성 민원을 넣으면 정화문과 요구 카드, 위험 유형을 JSON으로 함께 내놓습니다.",
        "아래처럼 데이터 합성, JSON 검증, 다중 라벨 분류, QLoRA, 다중 과제 학습까지 여러 LLM 기술을 썼습니다. 정리하면 "
        "분류기는 위험을 알리고, 정화 모델은 요구를 살려 다시 쓰는 분업입니다.",
    ]),
    (7, "결과 1: 공개 데이터에 없던 위험도 판정", [
        "분류기 결과입니다. F1은 0부터 1 사이로, 높을수록 정확합니다. 공개 데이터만 쓴 1차와 합성 민원을 더한 2차를 "
        "비교하면, 욕설과 모욕, 차별은 성능을 그대로 유지했고, 1차에서는 데이터가 없어 판정할 수 없던 무례, 협박, 압박, "
        "스토킹을 2차에서는 0.98 이상으로 판정했습니다. 전체 macro F1은 0.68에서 0.84로 올랐습니다.",
        "다만 한계도 확인했습니다. 학습에 없던 새로운 협박 문구로 바꿔 시험하면 탐지율이 절반으로 떨어졌고, 성희롱은 공개 "
        "데이터가 부족해서 아직 대부분 놓칩니다.",
    ]),
    (8, "결과 2: 유해 문구는 거의 다 걷고, 요구는 지켰다", [
        "가장 중요한 정화 결과입니다. 학습에 쓰지 않은 시험 민원 668건에서, 넣었던 유해 문구가 결과에 남은 비율을 쟀습니다. "
        "아무것도 안 하면 100퍼센트, 욕설 단어가 든 문장을 지우는 필터는 61.1퍼센트, 민원 쿠션은 0.4퍼센트였습니다. 필터가 "
        "약한 이유는 '앞에서 기다릴게' 같은 협박이 욕설 단어 없이도 위협이 되기 때문입니다.",
        "동시에 요구가 정화문에 살아 있는 비율은 원문을 그대로 둘 때와 같은 64퍼센트를 지켰고, 국민신문고 같은 정당한 "
        "항의는 97퍼센트 보존했습니다. 필터로는 할 수 없는 요구 추출과 위험 유형 판정도 함께 합니다.",
    ]),
    (9, "데모: 담당자 대시보드", [
        "(데모 화면으로 전환하고 접수함에서 '공사 소음'을 고른다)",
        "이제 실제 화면을 보여 드리겠습니다. 공사 소음 민원을 고르면 맨 위에 강도 4, 위협이라는 배너가 뜨고, 관리자에게 "
        "공유하라고 안내합니다. 담당자에게는 위협 문장이 빠진 정중한 민원만 보이고, 옆에는 요구 유형과 대상, 장소가 요구 "
        "카드로 정리됩니다. 원문은 흐리게 가려 두었다가 필요할 때만 열어 보거나 증거로 저장합니다.",
        "(새 민원 입력 칸에 '퇴근 몇 시에 하냐? 앞에서 기다릴게.'가 들어간 가로등 민원을 입력하고 분석)",
        "이번에는 새 민원을 직접 입력해 보겠습니다. 학습한 모델이 인터넷 연결 없이 이 노트북에서 글자를 써 내려가고, "
        "10초 안팎이면 끝납니다. 스토킹 표현은 걸러지고 가로등을 고쳐 달라는 요구만 남았습니다. 분류기로 다시 재 보면 "
        "사생활 침해 점수가 100에서 0으로 떨어집니다.",
    ]),
    (10, "결론과 한계", [
        "정리하겠습니다. 민원 쿠션은 탐지에서 끝나지 않고 요구까지 살려 전달하고, 정당한 항의를 지우지 않는지 직접 "
        "측정했으며, 작은 모델이라 기관 안에서 돌아가서 개인정보가 담긴 민원을 밖으로 보내지 않습니다.",
        "한계도 분명합니다. 첫째, 합성 데이터에 의존해서 익명화한 실제 민원으로 따로 시험해야 합니다. 둘째, 처음 보는 "
        "표현에서는 유해 잔존율이 7.5퍼센트로 올라서, 끼워 넣는 문구를 늘려 다시 학습해 보니 6.2퍼센트로 조금 줄었습니다. "
        "다른 지표는 그대로라 오늘 데모는 기존 모델로 보여 드렸습니다. 셋째, 민원 1건에 "
        "10초에서 20초가 걸려 더 작은 모델을 시험할 계획입니다. 넷째, 지금은 글 민원과 전화 녹취만 다뤄서 통화 중인 "
        "담당자는 보호하지 못합니다. 앞으로 AI가 전화를 먼저 받아 음성을 텍스트로 바꿔 걸러 주는 방향으로 넓히고 싶습니다.",
        "가장 큰 과제는 실제 민원으로의 일반화입니다. 들어 주셔서 감사합니다.",
    ]),
    (11, "참고 1: 데이터 출처와 라이선스", ["(질문이 나오면 보여 주는 장, 발표에서는 넘어감)"]),
    (12, "참고 2: 참고문헌과 생성형 AI 사용 범위", ["(질문이 나오면 보여 주는 장, 발표에서는 넘어감)"]),
]

# 예상 질문과 답변 (발표 시간에는 넣지 않음)
QA = [
    ("전화 민원도 처리하나요? 담당자가 전화를 직접 받으면 이미 욕설을 다 들은 뒤라 쿠션이 아니지 않나요?",
     ["맞습니다. 이 모델은 글로 접수된 민원과 전화 녹취 기록을 대상으로 합니다. 온라인 민원이나 학부모 문자처럼 글로 "
      "들어오는 민원은 담당자가 원문을 읽기 전에 걸러 주기 때문에 쿠션 역할이 온전히 성립합니다.",
      "전화는 통화한 담당자를 보호하지는 못합니다. 대신 녹취를 넘겨받아 처리하는 담당자는 원문 대신 정화된 글과 요구 카드만 "
      "보고 일할 수 있고, 협박 같은 위험한 통화는 관리자에게 자동으로 표시되며, 원문은 증거로 남습니다.",
      "앞으로는 AI가 전화를 먼저 받아 음성을 텍스트로 변환하고, 공격적인 표현을 걸러 담당자에게 전달하는 방향으로 넓히고 "
      "싶습니다. 그러려면 음성 인식 모델을 앞에 붙이고, 지금 민원 1건에 10초에서 20초 걸리는 처리 시간을 실시간 수준으로 "
      "줄여야 합니다."]),
    ("요구 보존율이 원문을 그대로 둔 경우와 같은 64%인데, 이게 좋은 결과인가요?",
     ["요구 보존율은 정답 요구 문구가 정화문에 글자 그대로 남았는지 보는 엄격한 지표라, 원문을 손대지 않아도 63.7%가 "
      "나옵니다. 민원 쿠션이 63.8%라는 것은 공격성을 걷어내면서도 원문만큼 요구를 지켰다는 뜻이고, 욕설 필터는 문장을 "
      "통째로 지워서 60.9%로 떨어졌습니다.",
      "또 글자 기준이라 요구를 다른 말로 바꿔 써도 놓친 것으로 셉니다. 표본 90건을 뜻 기준으로 다시 판정하니 요구 "
      "보존율은 88.4%였습니다. 사람이 쓴 정답 정화문도 글자 기준으로 재면 76.5%에 그칩니다."]),
    ("욕설 필터만으로는 왜 부족한가요?",
     ["직접 만든 예시 민원 8건을 욕설 단어가 든 문장만 지우는 필터에 넣어 보니, 5건에서 위협이나 모욕이 그대로 "
      "남았습니다. '앞에서 기다릴게'나 '징계 먹게 할 거다' 같은 협박과 스토킹은 욕설 단어 없이도 위협이 되기 때문입니다."]),
    ("합성 데이터의 품질은 어떻게 관리했나요?",
     ["한자가 섞이거나, 본문에 없는 요구를 지어내거나, 요구가 빠지거나, 지시와 다른 말투가 나온 결과는 자동 검사로 "
      "버리고 다시 만들었습니다. 처음 쓴 Qwen 7B는 무례한 말투를 잘 못 만들어 11%가 탈락했고, 한국어 모델 Kanana로 "
      "바꿔 탈락을 1.2%로 줄였습니다. 같은 민원에서 나온 예시는 같은 묶음에 넣어 시험 정답이 학습에 새지 않게 했습니다."]),
    ("재학습했는데 왜 새 모델을 쓰지 않았나요?",
     ["처음 보는 표현 340건에서 모델만으로는 유해 잔존율이 7.5%에서 6.2%로, 가장 센 강도 4는 10.2%에서 8.1%로 "
      "줄었습니다. 하지만 분류기로 한 번 더 거르는 안전장치까지 거친 최종값은 2.9%와 3.1%로 거의 같았고, 요구 보존율과 "
      "정당 항의 보존율도 그대로였습니다. 사용자가 보는 결과에 차이가 없어서 이미 검증을 마친 기존 모델을 데모에 썼습니다.",
      "실제 기사 발언 유형을 넣어 한 번 더 재학습한 모델도 처음 보는 표현에서는 5.4%까지 줄었습니다. 하지만 새로 모은 "
      "실제 발언 17개에서는 기존 모델과 똑같이 13개를 걸렀고, 원문에 없는 내용을 지어내는 경우가 생겨 쓰지 않았습니다. "
      "합성 시험 점수가 좋아져도 실제 발언에서는 이득이 없을 수 있다는 것을 확인했습니다."]),
    ("실제 악성 민원에도 통하나요?",
     ["기사에 실린 실제 악성 민원 발언으로 따로 시험했습니다. 발표한 구성은 첫 번째 묶음 23개 중 13개, 나중에 다른 "
      "기사에서 새로 모은 17개 중 13개를 정화문에서 걸러 냈고, 요구는 거의 다 살렸으며 정당한 항의는 지우지 않았습니다. 같은 발언에 "
      "욕설 필터는 23개 중 하나도 거르지 못했습니다.",
      "놓친 것은 대부분 욕설 없이 돌려 말하는 공격이었습니다. 공손하게 사생활을 캐묻거나, 아는 사람을 내세워 압박하거나, "
      "사적인 만남을 요구하는 말입니다. 이런 유형을 분류기에 더 학습시키니 새로 모은 17개 중 16개까지 걸렀습니다. "
      "다만 시험 발언이 40개뿐이라 보고서에서 더 자세히 다루겠습니다."]),
]

def syllables(text: str) -> float:
    hangul = len(re.findall(r"[가-힣]", text))
    digits = len(re.findall(r"[0-9]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    return hangul + 1.2 * digits + 0.5 * latin


def spoken(paras: list[str]) -> list[str]:
    return [p for p in paras if not p.startswith("(")]


def seconds(paras: list[str]) -> float:
    return sum(syllables(p) for p in spoken(paras)) / RATE * 60


def mmss(sec: float) -> str:
    sec = round(sec)
    return f"{sec // 60}:{sec % 60:02d}"


def set_font(run, size=None, bold=None, color=None, italic=None):
    run.font.name = FONT
    rpr = run._element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = rpr.makeelement(qn("w:rFonts"), {})
        rpr.insert(0, fonts)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        fonts.set(qn(attr), FONT)
    if size:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic
    if color is not None:
        run.font.color.rgb = color


def para(doc, text="", size=11, bold=False, color=None, italic=False, before=0, after=6, line=1.5, keep_next=False):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    pf.line_spacing = line
    pf.keep_with_next = keep_next
    if text:
        # OO(채울 자리)는 굵게 남색으로 눈에 띄게
        for i, chunk in enumerate(re.split(r"(OO)", text)):
            if not chunk:
                continue
            r = p.add_run(chunk)
            is_blank = chunk == "OO"
            set_font(r, size, bold or is_blank, NAVY if is_blank else color, italic)
    return p


def build() -> None:
    timings = [(n, title, seconds(paras)) for n, title, paras in SCRIPT]
    total = sum(t for _, _, t in timings) + DEMO_ACTION_SEC
    margin = LIMIT_SEC - total

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.2)
    sec.top_margin = sec.bottom_margin = Cm(2.0)
    normal = doc.styles["Normal"]
    normal.font.name = FONT
    normal.element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), FONT)

    para(doc, "민원 쿠션 발표 대본", size=20, bold=True, after=4, line=1.2)
    para(doc, "20221278 최동환 · 10분 발표 · 슬라이드 12장 (발표 10장, 참고 2장)", size=11, color=GRAY, after=2, line=1.2)
    para(doc, f"예상 시간 {mmss(total)} (말하기 {mmss(total - DEMO_ACTION_SEC)}, 데모 조작 {DEMO_ACTION_SEC}초) · "
              f"제한 10:00보다 {mmss(margin)} 짧음 · 1분에 280음절 기준", size=11, color=GRAY, after=2, line=1.2)
    para(doc, "괄호 안 문장은 화면 동작 안내(읽지 않음), 숫자는 Kaggle 학습 결과(2026-11-19)",
         size=10, color=GRAY, after=12, line=1.2)

    table = doc.add_table(rows=1, cols=4)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    widths = [Cm(1.4), Cm(9.6), Cm(2.6), Cm(2.6)]
    head = ["장", "제목", "예상 시간", "누적"]
    for c, (w, h) in enumerate(zip(widths, head)):
        cell = table.rows[0].cells[c]
        cell.width = w
        r = cell.paragraphs[0].add_run(h)
        set_font(r, 10, True)
    acc = 0.0
    for n, title, t in timings:
        acc += t + (DEMO_ACTION_SEC if n == DEMO_SLIDE else 0)
        row = table.add_row().cells
        for c, (w, v) in enumerate(zip(widths, [str(n), title, mmss(t) if t else "-", mmss(acc)])):
            row[c].width = w
            r = row[c].paragraphs[0].add_run(v)
            set_font(r, 10)

    for n, title, paras in SCRIPT:
        t = seconds(paras) + (DEMO_ACTION_SEC if n == DEMO_SLIDE else 0)
        para(doc, f"{n}. {title}", size=13, bold=True, before=16, after=2, line=1.2, keep_next=True)
        para(doc, f"약 {mmss(t)}", size=10, color=GRAY, after=6, line=1.2, keep_next=True)
        for p in paras:
            if p.startswith("("):
                para(doc, p, size=10, color=GRAY, italic=True, after=6)
            else:
                para(doc, p, size=11, after=8)

    para(doc, "예상 질문과 답변", size=15, bold=True, before=24, after=2, line=1.2, keep_next=True)
    para(doc, "(발표 시간에 포함하지 않음, 질문이 나오면 답변)", size=10, color=GRAY, italic=True, after=6, line=1.2,
         keep_next=True)
    for i, (q, answer) in enumerate(QA, 1):
        para(doc, f"질문 {i}. {q}", size=11, bold=True, before=8, after=4, line=1.3, keep_next=True)
        for a in answer:
            para(doc, a, size=11, after=8)

    doc.save(OUT)
    print(f"→ {OUT}")
    for n, title, t in timings:
        print(f"  {n:>2}. {mmss(t):>5}  {title}")
    print(f"총 {mmss(total)} (데모 조작 {DEMO_ACTION_SEC}초 포함) / 제한 10:00 → {mmss(margin)} 여유"
          f"{'' if margin >= 15 else '  ※ 15초 미만 여유: 대본을 줄여야 함'}")


if __name__ == "__main__":
    build()
