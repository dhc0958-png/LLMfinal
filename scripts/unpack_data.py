"""저장소에 압축해서 올린 데이터 파일(data/**/*.jsonl.gz)을 풀어 .jsonl 로 만든다.

  python scripts/unpack_data.py

GitHub 는 100MB 가 넘는 파일을 받지 않아서 data/public/classifier_train.jsonl 을 압축해 두었다.
이미 풀려 있으면 건너뛴다.
"""
from __future__ import annotations

import gzip
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    for gz in sorted((ROOT / "data").rglob("*.jsonl.gz")):
        out = gz.with_suffix("")
        if out.exists():
            print("이미 있음", out.relative_to(ROOT))
            continue
        with gzip.open(gz, "rb") as src, open(out, "wb") as dst:
            shutil.copyfileobj(src, dst)
        print("풂", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
