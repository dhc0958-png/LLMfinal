"""PowerPoint 로 슬라이드를 PNG(그리고 PDF)로 내보내 눈으로 확인한다.

  python presentation/render.py                 # 모든 장 → presentation/renders/slide01.png ...
  python presentation/render.py 3 5             # 3, 5장만
  python presentation/render.py --pdf           # PDF 도 함께

이미 켜져 있는 PowerPoint 에 붙어서 이 파일만 읽기 전용·창 없이 열고, 내보낸 뒤 이 파일만 닫는다.
PowerPoint 프로그램 자체는 끄지 않는다(사용 중인 다른 파일 보호).
"""
from __future__ import annotations

import sys
from pathlib import Path

import win32com.client

HERE = Path(__file__).resolve().parent
DECK = HERE / "민원쿠션_발표.pptx"
OUT = HERE / "renders"


def main(args: list[str]) -> None:
    want = {int(a) for a in args if a.isdigit()}
    OUT.mkdir(exist_ok=True)
    app = win32com.client.Dispatch("PowerPoint.Application")
    pres = app.Presentations.Open(str(DECK), True, False, False)  # 읽기 전용, 제목 없음 아님, 창 없음
    try:
        for i in range(1, pres.Slides.Count + 1):
            if want and i not in want:
                continue
            pres.Slides(i).Export(str(OUT / f"slide{i:02d}.png"), "PNG", 1600, 900)
        if "--pdf" in args:
            pres.SaveAs(str(HERE / "민원쿠션_발표.pdf"), 32)  # 32 = PDF
        print(f"{pres.Slides.Count}장 중 {len(want) or pres.Slides.Count}장 → {OUT}")
    finally:
        pres.Close()


if __name__ == "__main__":
    main(sys.argv[1:])
