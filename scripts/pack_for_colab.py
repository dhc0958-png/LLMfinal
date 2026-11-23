"""Colab 에 올릴 묶음 만들기 → dist/cushion_colab.zip

  python scripts/pack_for_colab.py              # 코드 + 설정 + 공개 통합 데이터 + 합성 데이터(있으면)
  python scripts/pack_for_colab.py --with-mock  # 가짜 데이터도 포함 (Colab 에서 흐름만 시험할 때)

만든 zip 을 Google Drive '내 드라이브/minwon-cushion/' 에 올린 뒤 notebooks/ 의 노트북을 실행하세요.
원본 공개 데이터(data/raw)는 넣지 않습니다(용량·재배포 조건). 개인 Drive 에만 올리고 공개하지 마세요.
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "dist" / "cushion_colab.zip"

ALWAYS = ["cushion/*.py", "configs/*.toml", "configs/lexicon/*.txt", "requirements-colab.txt", "scripts/parallel_synth.py",
          "data/seed/*.jsonl", "data/public/*.jsonl"]
SYNTH = ["data/train/*.jsonl", "data/train_sent/*.jsonl", "data/synth/toxic.jsonl", "data/synth/seeds.jsonl"]
PART = 9 * 1024 * 1024
MOCK = ["data/train_mock/*.jsonl", "data/synth_mock/toxic.jsonl"]


def main(with_mock: bool) -> None:
    patterns = ALWAYS + SYNTH + (MOCK if with_mock else [])
    files = sorted({p for pat in patterns for p in ROOT.glob(pat) if p.is_file()})
    if not any(p.match("data/public/*.jsonl") for p in files):
        raise SystemExit("data/public 이 비어 있습니다. 먼저 `python -m cushion.public` 을 실행하세요.")
    has_synth = any(p.match("data/train/sft_train.jsonl") for p in files)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in files:
            z.write(p, p.relative_to(ROOT).as_posix())
    # 노트북도 같은 폴더에 두어, dist 폴더 안 파일을 Drive 에 한 번에 올리면 되게 한다
    import shutil

    for nb in sorted((ROOT / "notebooks").glob("*.ipynb")):
        shutil.copy2(nb, OUT.parent / nb.name)
    # 브라우저 업로드 도구는 한 번에 10MB 까지라 9MB 조각도 만든다 (노트북이 조각을 합쳐서 씀)
    for old in OUT.parent.glob(OUT.name + ".part*"):
        old.unlink()
    data = OUT.read_bytes()
    for i in range(0, len(data), PART):
        (OUT.parent / f"{OUT.name}.part{i // PART:02d}").write_bytes(data[i:i + PART])
    print(f"{len(files)}개 파일 → {OUT} ({OUT.stat().st_size / 1e6:.1f} MB) + 노트북 3개"
          f" (조각 {-(-len(data) // PART)}개: zip 대신 조각들을 올려도 됨)")
    print(f"합성 민원 학습 데이터: {'포함' if has_synth else '없음 → Colab 에서 notebooks/00_synth_open_model.ipynb 로 만들기'}")
    print("다음: 이 zip 을 Google Drive '내 드라이브/minwon-cushion/' 에 올리기")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-mock", action="store_true")
    main(ap.parse_args().with_mock)
