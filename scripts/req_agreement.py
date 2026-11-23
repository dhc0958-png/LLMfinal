"""사람 판정(report/요구보존_사람판정_30건.xlsx)과 Claude 판정의 일치도.

  python scripts/req_agreement.py

출력: 3단계(O/△/X) 일치율·Cohen's kappa, 2단계(O vs △·X) 일치율·kappa, 서로 다르게 본 항목.
주의: 30개는 Claude 판정 기준 '완전 보존 18 + 일부·누락 12'로 층화 추출했으므로 일치도 계산용이지 보존율 추정용이 아니다.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parent.parent
XLSX = ROOT / "report" / "요구보존_사람판정_30건.xlsx"
KEY = ROOT / "outputs" / "req_judge" / "human30_key.json"
MAP = {"O": 1.0, "o": 1.0, "△": 0.5, "X": 0.0, "x": 0.0}


def kappa(a: list, b: list) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(a) | set(b)) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main() -> None:
    key = {x["no"]: x for x in json.loads(KEY.read_text(encoding="utf-8"))["items"]}
    ws = load_workbook(XLSX)["판정"]
    human, claude, diff, empty = [], [], [], []
    for row in ws.iter_rows(min_row=2, values_only=True):
        no, cleaned, req, mark = row[0], row[1], row[2], (row[3] or "").strip()
        if no not in key:
            continue
        if mark not in MAP:
            empty.append(no)
            continue
        h, c = MAP[mark], key[no]["claude"]
        human.append(h)
        claude.append(c)
        if h != c:
            diff.append({"no": no, "사람": mark, "Claude": {1.0: "O", 0.5: "△", 0.0: "X"}[c], "요구": req})
    if empty:
        print(f"판정이 비어 있거나 O/△/X 가 아닌 번호: {empty}")
    if not human:
        sys.exit("판정이 하나도 없습니다.")
    n = len(human)
    agree3 = sum(x == y for x, y in zip(human, claude)) / n
    hb, cb = [x == 1.0 for x in human], [x == 1.0 for x in claude]
    agree2 = sum(x == y for x, y in zip(hb, cb)) / n
    out = {"n": n, "agree_3class": round(agree3, 3), "kappa_3class": round(kappa(human, claude), 3),
           "agree_binary": round(agree2, 3), "kappa_binary": round(kappa(hb, cb), 3),
           "human_mean": round(sum(human) / n, 3), "claude_mean": round(sum(claude) / n, 3), "disagreements": diff}
    (ROOT / "outputs" / "req_judge" / "human30_agreement.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                                                         encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
