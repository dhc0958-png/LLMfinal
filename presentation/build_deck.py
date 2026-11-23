"""민원 쿠션 발표 슬라이드 만들기 (python-pptx, PPT_양식_프롬프트.md 규격).

  python presentation/build_deck.py      # → presentation/민원쿠션_발표.pptx

숫자는 손으로 옮겨 적지 않고 데이터·데모 엔진에서 직접 계산한다.
결과 장의 '학습 후 채움' 칸은 Colab 학습이 끝나면 채운다.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_CONNECTOR
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cushion.analyzer import Analyzer, load_examples  # noqa: E402

OUT = ROOT / "presentation" / "민원쿠션_발표.pptx"
SNAPSHOT = ROOT / "presentation" / "assets" / "last_saved_by_claude.pptx"
ASSETS = ROOT / "presentation" / "assets"

FONT = "맑은 고딕"
BG = None  # 기본 배경(흰색). 양식의 미색을 쓰려면 RGBColor(0xFA, 0xF8, 0xF4)
TITLE = RGBColor(0x1A, 0x1A, 0x1A)
BODY = RGBColor(0x33, 0x33, 0x33)
GRAY = RGBColor(0x76, 0x76, 0x76)
NAVY = RGBColor(0x1F, 0x4E, 0x79)
ORANGE = RGBColor(0xC5, 0x5A, 0x11)
REF = RGBColor(0xA6, 0xA6, 0xA6)
GRID = RGBColor(0xD9, 0xD9, 0xD9)
LINE = RGBColor(0xC8, 0xC8, 0xC8)
TABLE_STYLE = "{5940675A-B579-460E-94D1-54222C63F5DA}"

L, R = 0.6, 12.73          # 좌우 여백 안쪽
CONTENT_W = R - L


# 글자·문단 도우미
def style_run(run, size=None, color=None, bold=None):
    f = run.font
    if size is not None:
        f.size = Pt(size)
    if bold is not None:
        f.bold = bold
    if color is not None:
        f.color.rgb = color
    rpr = run._r.get_or_add_rPr()
    rpr.set("lang", "ko-KR")
    rpr.set("altLang", "en-US")
    for tag in ("a:latin", "a:ea", "a:cs"):
        for el in rpr.findall(qn(tag)):
            rpr.remove(el)
    for tag in ("a:latin", "a:ea", "a:cs"):
        el = etree.SubElement(rpr, qn(tag))
        el.set("typeface", FONT)


def style_para(p, align=PP_ALIGN.LEFT, line=1.15, after=0, bullet=False):
    p.alignment = align
    p.line_spacing = line
    p.space_after = Pt(after)
    ppr = p._p.get_or_add_pPr()
    ppr.set("eaLnBrk", "0")  # 한글이 단어 중간에서 끊기지 않게
    if bullet:
        ppr.set("marL", str(Inches(0.25)))
        ppr.set("indent", str(-Inches(0.22)))
        for tag in ("a:buNone", "a:buFont", "a:buChar"):
            for el in ppr.findall(qn(tag)):
                ppr.remove(el)
        bu_font = etree.SubElement(ppr, qn("a:buFont"))
        bu_font.set("typeface", "Arial")
        bu_char = etree.SubElement(ppr, qn("a:buChar"))
        bu_char.set("char", "•")


def fill_text_frame(tf, paras, size, color, bold, align, line, after, anchor):
    """paras: 문단 목록. 문단은 문자열, (글, 옵션) 조각 목록, 또는 {"runs":..., "bullet":..} 사전."""
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.03)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    for i, spec in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        bullet = False
        p_after = after
        if isinstance(spec, dict):
            bullet = spec.get("bullet", False)
            p_after = spec.get("after", after)
            runs = spec["runs"]
        else:
            runs = spec
        if isinstance(runs, str):
            runs = [(runs, {})]
        style_para(p, align=align, line=line, after=p_after, bullet=bullet)
        for text, opt in runs:
            r = p.add_run()
            r.text = text
            style_run(r, size=opt.get("size", size), color=opt.get("color", color), bold=opt.get("bold", bold))


def text(slide, name, x, y, w, h, paras, size=16, color=BODY, bold=False, align=PP_ALIGN.LEFT, line=1.15,
         after=0, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    box.name = name
    fill_text_frame(box.text_frame, paras if isinstance(paras, list) else [paras], size, color, bold, align, line,
                    after, anchor)
    return box


def hline(slide, x1, y, x2, name="구분선"):
    ln = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y), Inches(x2), Inches(y))
    ln.name = name
    ln.line.color.rgb = LINE
    ln.line.width = Emu(int(Inches(0.012)))
    return ln


def vline(slide, x, y1, y2, name="구분선"):
    ln = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x), Inches(y1), Inches(x), Inches(y2))
    ln.name = name
    ln.line.color.rgb = LINE
    ln.line.width = Emu(int(Inches(0.012)))
    return ln


def table(slide, name, x, y, col_w, rows, size=15, row_h=0.42, header=False, bold_first=True):
    """rows: 행 목록, 칸은 문자열 또는 (글, 옵션) 조각 목록."""
    shape = slide.shapes.add_table(len(rows), len(col_w), Inches(x), Inches(y), Inches(sum(col_w)),
                                   Inches(row_h * len(rows)))
    shape.name = name
    tbl = shape.table
    tblpr = tbl._tbl.tblPr
    tblpr.set("firstRow", "0")
    tblpr.set("bandRow", "0")
    sid = tblpr.find(qn("a:tableStyleId"))
    if sid is None:
        sid = etree.SubElement(tblpr, qn("a:tableStyleId"))
    sid.text = TABLE_STYLE
    for j, w in enumerate(col_w):
        tbl.columns[j].width = Inches(w)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.fill.background()
            cell.margin_left = cell.margin_right = Inches(0.11)
            cell.margin_top = cell.margin_bottom = Inches(0.04)
            is_bold = (header and i == 0) or (bold_first and j == 0)
            col = TITLE if is_bold else BODY
            if isinstance(val, str):
                runs = [(val, {})]
            elif isinstance(val, tuple):  # (글, 옵션) 조각 하나
                runs = [val]
            else:
                runs = val
            fill_text_frame(cell.text_frame, [runs], size, col, is_bold, PP_ALIGN.LEFT, 1.1, 0, MSO_ANCHOR.MIDDLE)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    return shape


def chart_fonts(chart, size=12):
    chart.font.size = Pt(size)
    chart.font.name = FONT
    root = chart._chartSpace
    for rpr in root.iter(qn("a:defRPr"), qn("a:rPr")):
        for tag in ("a:latin", "a:ea", "a:cs"):
            for el in rpr.findall(qn(tag)):
                rpr.remove(el)
        for tag in ("a:latin", "a:ea", "a:cs"):
            etree.SubElement(rpr, qn(tag)).set("typeface", FONT)
        rpr.set("lang", "ko-KR")


def bar_chart(slide, name, x, y, w, h, categories, series, horizontal=True, fmt="#,##0", size=13, gap=55,
              major_unit=None):
    """series: [(이름, 값 목록, 색)] — 주 계열 남색, 대비 주황, 참고 회색."""
    data = CategoryChartData(number_format=fmt)
    data.categories = categories
    for s_name, values, _ in series:
        data.add_series(s_name, values)
    kind = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
    gf = slide.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), data)
    gf.name = name
    chart = gf.chart
    chart.has_title = False
    chart.has_legend = True
    chart.legend.position = XL_LEGEND_POSITION.BOTTOM
    chart.legend.include_in_layout = False
    chart.legend.font.size = Pt(size - 1)
    plot = chart.plots[0]
    plot.gap_width = gap
    plot.vary_by_categories = False  # 계열 하나 = 범례 한 줄
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format = fmt
    dl.number_format_is_linked = False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size = Pt(size - 1)
    dl.font.color.rgb = BODY
    for s, (_, _, color) in zip(plot.series, series):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = color
        s.invert_if_negative = False
    va, ca = chart.value_axis, chart.category_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = GRID
    va.major_gridlines.format.line.width = Pt(0.75)
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(size - 1)
    va.tick_labels.font.color.rgb = GRAY
    va.tick_labels.number_format = fmt
    va.tick_labels.number_format_is_linked = False
    if major_unit:
        va.major_unit = major_unit
    ca.format.line.color.rgb = REF
    ca.tick_labels.font.size = Pt(size)
    ca.tick_labels.font.color.rgb = BODY
    if horizontal:
        ca.reverse_order = True  # 첫 항목이 맨 위
    chart_fonts(chart, size)
    return gf


# 장 틀
class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width = Inches(13.333)
        self.prs.slide_height = Inches(7.5)
        if BG is not None:
            for obj in [self.prs.slide_master, *self.prs.slide_layouts]:
                obj.background.fill.solid()
                obj.background.fill.fore_color.rgb = BG
        self.blank = self.prs.slide_layouts[6]
        self.n = 0

    def slide(self, title: str | None = None, sub: str | None = None):
        s = self.prs.slides.add_slide(self.blank)
        if BG is not None:
            s.background.fill.solid()
            s.background.fill.fore_color.rgb = BG
        self.n += 1
        if title is not None:
            text(s, "제목", 0.6, 0.35, 12.1, 0.75, title, size=26, color=TITLE, bold=True, anchor=MSO_ANCHOR.MIDDLE)
            text(s, "쪽 번호", 12.2, 7.0, 0.53, 0.3, str(self.n), size=10, color=GRAY, align=PP_ALIGN.RIGHT)
        if sub:
            text(s, "설명", 0.6, 1.08, 12.1, 0.4, sub, size=15, color=GRAY)
        return s

    def conclusion(self, s, words, placeholder=False):
        text(s, "결론", 0.6, 6.32, 12.1, 0.5, words, size=19, color=GRAY if placeholder else NAVY, bold=True,
             anchor=MSO_ANCHOR.MIDDLE)

    def save(self, task: str = "rebuild"):
        """양식 1번 규칙: PowerPoint 에서 직접 고친 판은 덮어쓰지 않고, 열려 있으면 저장하지 않는다.
        고치기 전에 '파일명_before_작업이름.pptx' 백업을 만든다."""
        import filecmp
        import shutil

        lock = OUT.with_name("~$" + OUT.name)
        if lock.exists():
            raise SystemExit(f"PowerPoint 가 {OUT.name} 을 열고 있습니다. 파일을 닫은 뒤 다시 실행하세요.")
        if OUT.exists() and SNAPSHOT.exists() and not filecmp.cmp(OUT, SNAPSHOT, shallow=False):
            raise SystemExit(f"{OUT.name} 이 마지막으로 만든 판과 다릅니다(PowerPoint 에서 고친 것으로 보임). "
                             "덮어쓰지 않습니다 — 고친 부분을 비교해 반영한 뒤 진행하세요.")
        if OUT.exists():
            shutil.copy2(OUT, OUT.with_name(f"{OUT.stem}_before_{task}.pptx"))  # 백업
        self.prs.save(OUT)
        shutil.copy2(OUT, SNAPSHOT)  # 다음 비교용: 내가 마지막으로 저장한 판


# 숫자 (데이터·엔진에서 계산)
PUBLIC_SIZES = [  # cushion.public 통합 때 원본 행 수
    ("K-HATERS", 192_158), ("K-MHaS", 109_692), ("KOLD", 40_429), ("UnSmile", 18_742), ("KOTOX", 13_764),
    ("악성댓글", 10_000), ("BEEP!", 8_367), ("욕설 감지", 5_825), ("APEACH", 3_770),
]
# Kaggle 학습 결과 (로그에서 옮김, 진행상황.md 와 같음)
#  분류기: minwon-01-classifier v1(공개만) / v2(+합성, scriptVersionId=371180340), test 라벨별 F1
CLS_V1 = {"PROFANITY": 0.897, "INSULT": 0.775, "DISCRIMINATION": 0.835, "SEXUAL": 0.0, "OFFENSIVE": 0.884}
CLS_V2 = {"PROFANITY": (3658, 0.896), "INSULT": (3652, 0.787), "DISCRIMINATION": (13156, 0.834),
          "SEXUAL": (209, 0.158), "OFFENSIVE": (26201, 0.886), "RUDE": (425, 0.993), "THREAT": (53, 0.991),
          "INTIMIDATION": (51, 0.981), "PRIVACY": (48, 1.000)}
CLS_MACRO = (0.678, 0.836)
#  정화: minwon-03-eval-full (test 668건 전체, 세 방식 같은 민원)
CLEAN = {  # 지표: (그대로 두기, 욕설 필터, 민원 쿠션 3B), None = 기능 없음
    "유해 잔존율 (낮을수록 좋음)": ("100%", "61.1%", "0.4%"),
    "요구 보존율": ("63.7%", "60.9%", "63.8%"),
    "정당 항의 보존율": ("100%", "100%", "97.0%"),
    "요구 추출 F1": (None, None, "53.0%"),
    "위험 라벨 F1": (None, "26.1%", "82.7%"),
    "내용 유사도 chrF": ("51.1", "50.1", "53.1"),
}
#  합성: minwon-00-synth v2 (Kanana 1.5 8B) 품질 검사 통과 / v1 (Qwen2.5-7B)
SYNTH = {"seeds": 1530, "examples": 6746, "seed_pass": "96.9%", "ex_pass": "98.8%", "ex_pass_v1": "88.8%"}

LABEL_KO = {"RUDE": "무례", "PROFANITY": "욕설", "INSULT": "모욕", "DISCRIMINATION": "차별", "THREAT": "협박",
            "INTIMIDATION": "부당 압박", "PRIVACY": "사생활·스토킹", "SEXUAL": "성희롱"}


def public_label_counts():
    import json

    names = None
    pos = {}
    test_pos = {}
    for split, store in (("train", pos), ("test", test_pos)):
        with open(ROOT / "data" / "public" / f"classifier_{split}.jsonl", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                names = r["label_names"]
                for n, y in zip(names, r["labels"]):
                    store[n] = store.get(n, 0) + y
    rows = {}
    for split in ("train", "valid", "test"):
        with open(ROOT / "data" / "public" / f"classifier_{split}.jsonl", encoding="utf-8") as f:
            rows[split] = sum(1 for _ in f)
    return pos, test_pos, rows


def filter_misses():
    an = Analyzer("rule")
    out = []
    for ex in load_examples():
        r = an.analyze(ex["text"], "rule")
        out.append((ex["title"], r["filter_compare"]["missed_threats"]))
    return out


def man(n: int) -> str:
    return f"{n / 10000:.1f}만"


def demo_image() -> Path:
    """데모 화면의 연회색 바탕(#F4F6F8)을 투명하게 해서 슬라이드 미색 바탕과 어울리게 한다."""
    from PIL import Image

    src, dst = ASSETS / "demo_result.png", ASSETS / "demo_result_t.png"
    im = Image.open(src).convert("RGBA")
    px = im.load()
    for yy in range(im.height):
        for xx in range(im.width):
            r, g, b, _ = px[xx, yy]
            if abs(r - 244) <= 2 and abs(g - 246) <= 2 and abs(b - 248) <= 2:
                px[xx, yy] = (r, g, b, 0)
    im.save(dst)
    return dst


# 슬라이드
def build(task: str = "rebuild"):
    d = Deck()
    pos, test_pos, nrows = public_label_counts()
    total_rows = sum(nrows.values())
    misses = filter_misses()
    n_missed = sum(1 for _, m in misses if m > 0)

    # 1. 표지
    s = d.slide()
    text(s, "제목", 0.6, 2.35, 12.1, 0.9, "민원 쿠션", size=40, color=TITLE, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    text(s, "부제", 0.6, 3.3, 12.1, 0.6, "악성 민원에서 공격성은 걸러내고 요구는 살리는 소형 언어 모델", size=22,
         color=BODY, anchor=MSO_ANCHOR.MIDDLE)
    hline(s, 0.6, 4.25, 6.0)
    text(s, "학번·이름", 0.6, 4.55, 12.1, 0.6, "20221278 최동환", size=24, color=BODY, anchor=MSO_ANCHOR.MIDDLE)

    # 2. 문제
    s = d.slide("문제: 탐지만으로는 담당자를 지킬 수 없다")
    text(s, "라벨", 0.6, 1.45, 5.7, 0.4, "들어온 민원", size=16, color=GRAY, bold=True)
    text(s, "원문 예시", 0.6, 1.95, 5.7, 3.9, [[
        ("□□로 공사장에서 아침 6시 반부터 굴착 소음이 나서 애가 잠을 못 잔다. 작업 시간이 규정에 맞는지 확인하고 "
         "위반이면 당장 멈추게 해. ", {}),
        ("계속 이딴 식이면 구청에 찾아가서 가만 안 둔다.", {"color": ORANGE, "bold": True}),
    ]], size=20, line=1.35)
    vline(s, 6.65, 1.5, 5.9)
    text(s, "라벨", 7.0, 1.45, 5.73, 0.4, "담당자에게 전달", size=16, color=NAVY, bold=True)
    text(s, "정화 예시", 7.0, 1.95, 5.73, 2.2,
         "□□로 공사장에서 아침 6시 반부터 굴착 소음이 나서 아이가 잠을 못 잡니다. 작업 시간이 규정에 맞는지 "
         "확인하고, 위반이면 공사를 멈추게 해 주세요.", size=20, line=1.35)
    table(s, "요구 카드", 7.0, 4.5, [1.5, 4.23], [
        ["요구", "작업 시간 확인, 위반 시 공사 중지"],
        ["위험", "협박 → 관리자에게 공유"],
    ], size=17, row_h=0.55)
    d.conclusion(s, "공격성만 걷어내고 요구는 그대로 살릴 수 있을까?")

    # 3. 기준
    s = d.slide("기준: 공격은 걷어내고, 정당한 항의는 남긴다")
    hd = {"bold": True, "color": TITLE}
    table(s, "강도 표", 0.6, 1.5, [0.85, 2.9, 3.15], [
        [("강도", hd), ("민원", hd), ("처리", hd)],
        ["0", "정중한 민원", "그대로"],
        ["1", "화났지만 정당한 항의", "그대로"],
        ["2", "반말·비꼼 (무례)", "말투만 순화"],
        ["3", "욕설·모욕·차별", ("걷어냄", {"color": ORANGE, "bold": True})],
        ["4", "협박·스토킹·성희롱", ("걷어냄 + 관리자 공유", {"color": ORANGE, "bold": True})],
    ], size=18, row_h=0.66)
    text(s, "소제목", 7.85, 1.5, 4.88, 0.5, "지우지 않는 강한 표현", size=21, color=NAVY, bold=True)
    text(s, "경계 목록", 7.85, 2.2, 4.88, 3.5, [
        {"runs": "정당한 비판과 분노", "bullet": True},
        {"runs": "국민신문고·감사 청구 예고", "bullet": True},
        {"runs": "법적 대응·언론 제보 예고", "bullet": True},
        {"runs": "같은 요구의 반복, 책임자 면담 요구", "bullet": True},
    ], size=19, line=1.25, after=10)
    d.conclusion(s, "검열이 아닌 보호: 정당한 항의는 정답에도 그대로 남겨 학습")

    # 4. 데이터
    order = ["PROFANITY", "INSULT", "DISCRIMINATION", "THREAT", "INTIMIDATION", "PRIVACY", "SEXUAL", "RUDE"]
    s = d.slide("데이터: 공개 데이터의 빈칸을 합성 민원으로 채움")
    text(s, "라벨", 0.6, 1.45, 6.4, 0.4, "공개 혐오표현 9종, 라벨별 학습 문장 수", size=16, color=GRAY, bold=True)
    gf = bar_chart(s, "라벨 차트", 0.45, 1.85, 6.7, 4.3, [LABEL_KO[k] for k in order],
                   [("문장 수", [pos.get(k, 0) for k in order], NAVY)], size=14)
    gf.chart.has_legend = False
    stats = [(man(total_rows), "공개 혐오표현 문장 (9종 통합)", NAVY),
             ("0건", "협박·부당 압박·스토킹·무례", ORANGE),
             (f"{SYNTH['examples']:,}개", f"합성 민원 학습 예시 (정상 민원 {SYNTH['seeds']:,}건에서)", NAVY)]
    for i, (num, desc, col) in enumerate(stats):
        y = 1.5 + i * 1.5
        text(s, "핵심 숫자", 7.6, y, 5.13, 0.8, num, size=40, color=col, bold=True, anchor=MSO_ANCHOR.MIDDLE)
        text(s, "숫자 설명", 7.6, y + 0.8, 5.13, 0.5, desc, size=17, color=BODY)
    d.conclusion(s, "욕설·모욕·차별은 수만 건, 협박·스토킹은 0건 → 합성 민원으로 채움")

    # 5. 거꾸로 합성
    s = d.slide("방법: 정상 민원에서 거꾸로 만드는 악성 민원")
    num = {"bold": True, "color": NAVY}
    text(s, "단계", 0.6, 1.5, 6.0, 3.3, [
        {"runs": [("1  ", num), ("오픈 모델이 정상 민원과 요구 정답 생성", {})], "after": 14},
        {"runs": [("2  ", num), ("같은 민원을 화난·무례한 말투로 다시 쓰기", {})], "after": 14},
        {"runs": [("3  ", num), ("욕설·협박 문구를 끼워 넣고 위치 기록", {})], "after": 14},
        {"runs": [("4  ", num), ("출발한 정상 민원 = 정화 정답", {"bold": True})], "after": 14},
    ], size=19, line=1.2)
    text(s, "품질", 0.6, 4.75, 6.0, 1.1, [
        [("품질 검사 통과 ", {"color": BODY}), (SYNTH["ex_pass"], {"bold": True, "color": NAVY})],
        [("요구를 지어내거나 빠뜨린 결과는 버리고 다시 생성", {"size": 15, "color": GRAY})],
    ], size=19, line=1.25)
    vline(s, 6.85, 1.5, 5.9)
    text(s, "라벨", 7.2, 1.45, 5.53, 0.4, "정상 민원 1건 → 강도별 버전", size=16, color=GRAY, bold=True)
    tag = {"bold": True, "color": TITLE}
    text(s, "예시", 7.2, 2.0, 5.53, 3.8, [
        {"runs": [("강도 0  ", tag), ("저녁 7시 이후 주차 단속을 해 주세요.", {})], "after": 16},
        {"runs": [("강도 2  ", tag), ("저녁 7시 이후 단속 좀 해. 빨리.", {})], "after": 16},
        {"runs": [("강도 3  ", tag), ("아 ㅅㅂ 진짜. ", {"color": ORANGE, "bold": True}),
                  ("저녁 7시 이후 단속 좀 해.", {})], "after": 16},
        {"runs": [("강도 4  ", tag), ("저녁 7시 이후 단속 좀 해. ", {}),
                  ("퇴근 몇 시에 하냐? 앞에서 기다릴게.", {"color": ORANGE, "bold": True})]},
    ], size=18, line=1.25)
    d.conclusion(s, "정답을 알고 출발하므로 요구 보존을 자동으로 채점")

    # 6. 두 모델
    s = d.slide("모델: 역할을 나눈 두 개의 작은 모델")
    for x, head, items in ((0.6, "① 유해성 분류기", ["KcELECTRA-base (한국어 댓글로 사전학습)",
                                                    "위험 유형 8가지 + 공격 여부 동시 판정"]),
                           (7.0, "② 정화·요구 추출 모델", ["Qwen2.5-3B, 4비트 LoRA 미세조정 (QLoRA)",
                                                       "악성 민원 → 정화문·요구 카드·위험 유형"])):
        text(s, "소제목", x, 1.5, 5.73, 0.55, head, size=23, color=NAVY, bold=True)
        text(s, "설명", x, 2.25, 5.73, 2.0, [{"runs": t, "bullet": True} for t in items], size=19, line=1.25,
             after=10)
    vline(s, 6.65, 1.5, 4.2)
    hline(s, 0.6, 4.55, 12.73)
    text(s, "소제목", 0.6, 4.75, 12.1, 0.45, "쓰인 LLM 기술", size=16, color=GRAY, bold=True)
    text(s, "기술", 0.6, 5.2, 12.1, 0.6,
         "LLM 데이터 합성  ·  JSON 출력 검증  ·  다중 라벨 분류  ·  QLoRA 미세조정  ·  다중 과제 학습", size=18)
    d.conclusion(s, "분류기는 위험을 알리고, 정화 모델은 요구를 살려 다시 쓴다")

    # 7. 결과 1: 분류기
    s = d.slide("결과 1: 공개 데이터에 없던 위험도 판정")
    new4 = min(CLS_V2[k][1] for k in ("RUDE", "THREAT", "INTIMIDATION", "PRIVACY"))
    nv = {"bold": True, "color": NAVY}
    rows = [[("위험 유형", hd), ("1차 (공개만)", hd), ("2차 (+ 합성)", nv)]]
    for k, name in (("PROFANITY", "욕설"), ("INSULT", "모욕"), ("DISCRIMINATION", "차별")):
        rows.append([name, f"{CLS_V1[k]:.2f}", (f"{CLS_V2[k][1]:.2f}", nv)])
    rows.append(["무례·협박·압박·스토킹", ("데이터 없음", {"color": GRAY}), (f"{new4:.2f} 이상", nv)])
    rows.append(["성희롱", f"{CLS_V1['SEXUAL']:.2f}", (f"{CLS_V2['SEXUAL'][1]:.2f}", {"color": ORANGE, "bold": True})])
    rows.append([("macro-F1", hd), (f"{CLS_MACRO[0]:.2f}", hd), (f"{CLS_MACRO[1]:.2f}", nv)])
    table(s, "성능 표", 0.6, 1.5, [3.2, 2.4, 2.4], rows, size=18, row_h=0.62)
    text(s, "주의", 9.0, 1.5, 3.73, 4.3, [
        {"runs": [("주의", {"bold": True, "color": ORANGE})], "after": 10},
        {"runs": [("처음 보는 협박 문구", {"bold": True, "color": TITLE})]},
        {"runs": "탐지율 49%", "after": 14},
        {"runs": [("성희롱", {"bold": True, "color": TITLE})]},
        {"runs": "대부분 놓침 (공개 데이터 부족)"},
    ], size=18, line=1.3)
    d.conclusion(s, f"macro-F1 {CLS_MACRO[0]:.2f} → {CLS_MACRO[1]:.2f}: 합성 민원으로 새 위험 유형을 판정")

    # 8. 결과 2: 정화 비교
    s = d.slide("결과 2: 유해 문구는 거의 다 걷고, 요구는 지켰다")
    text(s, "라벨", 0.6, 1.45, 6.0, 0.4, "유해 잔존율 (낮을수록 좋음)", size=16, color=GRAY, bold=True)
    cats = ["그대로 두기", "욕설 필터", "민원 쿠션 3B"]
    vals = [float(CLEAN["유해 잔존율 (낮을수록 좋음)"][i].rstrip("%")) for i in range(3)]
    gf = bar_chart(s, "잔존율 차트", 0.45, 1.85, 6.2, 4.2, cats, [("유해 잔존율", vals, NAVY)], size=15,
                   fmt='0.0"%"', gap=70)
    gf.chart.has_legend = False
    from pptx.enum.chart import XL_TICK_LABEL_POSITION
    va = gf.chart.value_axis
    va.minimum_scale, va.maximum_scale = 0, 115   # 막대 옆 숫자가 들어갈 여백
    va.has_major_gridlines = False
    va.tick_label_position = XL_TICK_LABEL_POSITION.NONE   # 값은 막대 옆 숫자로 충분
    for pt, col in zip(gf.chart.plots[0].series[0].points, (REF, ORANGE, NAVY)):
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = col
    gray = {"color": GRAY}
    table(s, "비교 표", 6.95, 1.6, [2.6, 1.5, 1.68], [
        [("지표", hd), ("욕설 필터", hd), ("민원 쿠션", nv)],
        ["요구 보존율", CLEAN["요구 보존율"][1], (CLEAN["요구 보존율"][2], nv)],
        ["정당 항의 보존율", CLEAN["정당 항의 보존율"][1], (CLEAN["정당 항의 보존율"][2], nv)],
        ["위험 유형 F1", CLEAN["위험 라벨 F1"][1], (CLEAN["위험 라벨 F1"][2], nv)],
        ["요구 추출 F1", ("기능 없음", gray), (CLEAN["요구 추출 F1"][2], nv)],
    ], size=17, row_h=0.62)
    text(s, "캡션", 6.95, 4.85, 5.78, 0.8,
         f"시험용 합성 민원 668건 · 원문을 그대로 둬도 요구 보존율 {CLEAN['요구 보존율'][0]} "
         "(글자 그대로 비교하는 엄격한 지표)", size=14, color=GRAY, line=1.2)
    d.conclusion(s, "유해 잔존율 61.1% → 0.4%, 요구 보존율은 원문과 같은 64%")

    # 9. 데모
    s = d.slide("데모: 담당자 대시보드")
    pic = s.shapes.add_picture(str(demo_image()), Inches(0.6), Inches(1.35), height=Inches(4.45))
    pic.name = "데모 화면"
    text(s, "캡션", 0.6, 1.35 + pic.height / 914400 + 0.05, 6.0, 0.35,
         "노트북 CPU에서 인터넷 없이, 민원 1건 약 10~20초", size=13, color=GRAY)
    callouts = [("① 위험 배너", "강도·위험 유형, 협박이면 관리자 공유 안내"),
                ("② 전달 민원 + 요구 카드", "공격성을 걷어낸 문장과 요구 정리"),
                ("③ 원문", "흐리게 가리고 증거로 보관")]
    for i, (h, desc) in enumerate(callouts):
        y = 1.6 + i * 1.4
        text(s, "설명 제목", 7.0, y, 5.73, 0.5, h, size=21, color=NAVY, bold=True)
        text(s, "설명", 7.0, y + 0.52, 5.73, 0.6, desc, size=18, color=BODY)
    d.conclusion(s, "담당자는 원문 대신 정화문과 요구 카드만 보고 처리")

    # 10. 결론과 한계
    s = d.slide("결론과 한계")
    text(s, "소제목", 0.6, 1.45, 5.75, 0.5, "결론", size=22, color=NAVY, bold=True)
    text(s, "결론 목록", 0.6, 2.1, 5.75, 3.8, [
        {"runs": "탐지에서 끝나지 않고 요구까지 살려 전달", "bullet": True},
        {"runs": "정당한 항의를 지우지 않는지 직접 측정", "bullet": True},
        {"runs": "기관 안에서 도는 3B 모델: 민원 개인정보를 밖으로 보내지 않음", "bullet": True},
    ], size=19, line=1.25, after=12)
    vline(s, 6.65, 1.5, 5.9)
    text(s, "소제목", 7.0, 1.45, 5.73, 0.5, "한계와 다음 단계", size=22, color=NAVY, bold=True)
    limits = [("합성 데이터에 의존", "익명화한 실제 민원으로 시험"),
              ("처음 보는 표현에 약함 (잔존율 7.5%)", "문구를 늘려 재학습: 7.5% → 6.2%"),
              ("민원 1건 10~20초", "더 작은 모델로 단축"),
              ("전화는 녹취 기록만 처리", "AI가 전화를 받아 음성을 걸러 전달")]
    paras = []
    for a, b in limits:
        paras.append({"runs": [(a, {"bold": True, "color": TITLE})], "after": 0})
        paras.append({"runs": [("→ " + b, {"color": BODY})], "after": 9})
    text(s, "한계 목록", 7.0, 2.1, 5.73, 4.0, paras, size=17, line=1.2)
    d.conclusion(s, "가장 큰 과제는 실제 민원으로의 일반화")

    # 11. 참고: 데이터 출처
    s = d.slide("참고 1: 데이터 출처와 라이선스")
    table(s, "출처 표", 0.6, 1.4, [2.3, 6.9, 2.93], [
        [("데이터", {"bold": True, "color": TITLE}), ("주소", {"bold": True, "color": TITLE}),
         ("라이선스", {"bold": True, "color": TITLE})],
        ["K-HATERS", "github.com/ssu-humane/K-HATERS", "CC BY 4.0"],
        ["K-MHaS", "github.com/adlnlp/K-MHaS", "CC BY-SA 4.0"],
        ["KOLD", "github.com/boychaboy/KOLD", "연구 공개, 생성물 공개 금지"],
        ["UnSmile", "github.com/smilegate-ai/korean_unsmile_dataset", "상업 이용 시 문의"],
        ["KOTOX", "huggingface.co/datasets/ssgyejin/KOTOX", "MIT"],
        ["악성댓글", "github.com/ZIZUN/korean-malicious-comments-dataset", "MIT"],
        ["BEEP!", "github.com/kocohub/korean-hate-speech", "CC BY-SA 4.0"],
        ["욕설 감지", "github.com/2runo/Curse-detection-data", "MIT"],
        ["APEACH", "github.com/jason9693/APEACH", "CC BY-SA 4.0"],
        ["SmileStyle", "github.com/smilegate-ai/korean_smile_style_dataset", "CC BY-NC 4.0"],
        ["Qwen2.5-7B (합성 1차)", "huggingface.co/Qwen/Qwen2.5-7B-Instruct", "Apache 2.0"],
        ["Kanana 1.5 8B (합성 2차)", "huggingface.co/kakaocorp/kanana-1.5-8b-instruct-2505", "Apache 2.0"],
        ["Qwen2.5-3B (정화 모델)", "huggingface.co/Qwen/Qwen2.5-3B-Instruct", "Qwen Research (비상업)"],
    ], size=12, row_h=0.35)
    text(s, "캡션", 0.6, 6.4, 12.1, 0.35,
         "원본·합성 악성 데이터는 걸러내는 모델 학습에만 쓰고 공개하지 않음", size=12, color=GRAY)

    # 12. 참고: 문헌과 생성형 AI
    s = d.slide("참고 2: 참고문헌과 생성형 AI 사용 범위")
    text(s, "소제목", 0.6, 1.4, 7.3, 0.45, "참고문헌", size=20, color=TITLE, bold=True)
    refs = [
        "Jeong et al. (2022). KOLD: Korean Offensive Language Dataset. EMNLP.",
        "Lee et al. (2022). K-MHaS. COLING.",
        "Park et al. (2023). K-HATERS. Findings of EMNLP.",
        "Moon et al. (2020). BEEP! Korean Corpus of Online News Comments. SocialNLP.",
        "Yang et al. (2022). APEACH. Findings of EMNLP.",
        "Lee et al. (2025). KOTOX. arXiv:2510.10961.",
        "Dettmers et al. (2023). QLoRA. NeurIPS.",
        "Hu et al. (2022). LoRA. ICLR.",
        "Popović (2015). chrF. WMT.",
        "행정안전부·국민권익위원회 (2026.6.11). 반복·특이민원 기관 책임 대응 발표.",
        "중앙대 IXLab. LLM 기반 텍스트 감정 완화 기술을 활용한 악성 민원 필터링 시스템.",
    ]
    text(s, "참고문헌 목록", 0.6, 1.95, 7.3, 4.3, [{"runs": r, "bullet": True} for r in refs], size=13, line=1.15,
         after=2)
    vline(s, 8.15, 1.45, 6.2)
    text(s, "소제목", 8.45, 1.4, 4.28, 0.45, "생성형 AI 사용 범위", size=20, color=TITLE, bold=True)
    text(s, "AI 사용", 8.45, 1.95, 4.28, 4.3, [
        {"runs": [("Claude (Anthropic)", {"bold": True, "color": TITLE})], "after": 2},
        {"runs": "주제 탐색, 데이터·학습·평가·데모 코드 작성 보조, 슬라이드·대본 초안", "bullet": True, "after": 10},
        {"runs": [("Qwen2.5-7B, Kanana 1.5 8B", {"bold": True, "color": TITLE})], "after": 2},
        {"runs": "학습용 합성 민원 생성 (1차·2차, 품질 검사 후 사용)", "bullet": True, "after": 10},
        {"runs": [("본인", {"bold": True, "color": TITLE})], "after": 2},
        {"runs": "문제 설정, 라벨 기준, 결과 검토와 최종 판단", "bullet": True},
    ], size=14, line=1.2)

    d.save(task)
    print(f"{d.n}장 → {OUT}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="rebuild", help="백업 파일 이름에 붙일 작업 이름")
    build(ap.parse_args().task)
