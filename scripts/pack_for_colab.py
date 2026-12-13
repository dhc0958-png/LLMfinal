"""Colab 에 올릴 묶음 만들기 → dist/cushion_colab.zip

  python scripts/pack_for_colab.py              # 코드 + 설정 + 공개 통합 데이터 + 합성 데이터(있으면)
  python scripts/pack_for_colab.py --with-mock  # 가짜 데이터도 포함 (Colab 에서 흐름만 시험할 때)
  python scripts/pack_for_colab.py --with-disc  # 새 공개 차별 데이터도 포함 (08 큰 모델 노트북용, AI Hub 는 넣지 않음)
  python scripts/pack_for_colab.py --with-more  # 09 노트북용: KoSBi 엄격 + EthicsAI·KoBBQ·SQuARe + 성별 사전 문장
                                                #   (scripts/build_more.py 먼저. AI Hub·커뮤니티 문장은 넣지 않음)

만든 zip 을 Google Drive '내 드라이브/minwon-cushion/' 에 올린 뒤 notebooks/ 의 노트북을 실행하세요.
원본 공개 데이터(data/raw)는 넣지 않습니다(용량·재배포 조건). 개인 Drive 에만 올리고 공개하지 마세요.
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "dist" / "cushion_colab.zip"

ALWAYS = ["cushion/*.py", "configs/*.toml", "configs/lexicon/*.txt", "requirements-colab.txt", "scripts/parallel_synth.py",
          "data/seed/*.jsonl", "data/public/*.jsonl"]
SYNTH = ["data/train/*.jsonl", "data/train_sent/*.jsonl", "data/synth/toxic.jsonl", "data/synth/seeds.jsonl"]
PART = 9 * 1024 * 1024
MOCK = ["data/train_mock/*.jsonl", "data/synth_mock/toxic.jsonl"]
# 새 공개 데이터(KoMultiText·HateScore·KoSBi). AI Hub(data/disc_aihub)는 국외 반출이 안 되므로 절대 넣지 않는다
DISC = ["data/disc_public/*.jsonl"]
MORE = ["data/disc_public_strict/*.jsonl", "data/disc_more/*.jsonl", "data/gender/*.jsonl"]


def main(with_mock: bool, with_disc: bool = False, with_more: bool = False) -> None:
    patterns = ALWAYS + SYNTH + (MOCK if with_mock else []) + (DISC if with_disc else []) + (MORE if with_more else [])
    files = sorted({p for pat in patterns for p in ROOT.glob(pat) if p.is_file()})
    assert not any("disc_aihub" in p.as_posix() or "disc_extra" in p.as_posix() for p in files), "AI Hub·커뮤니티 데이터는 묶지 않는다"
    if with_more:   # 파일 이름뿐 아니라 문장 출처도 확인
        sys.path.insert(0, str(ROOT))
        from cushion import jsonl

        for p in files:
            if p.match("data/disc_*/*.jsonl") or p.match("data/gender/*.jsonl"):
                bad = {r.get("source") for r in jsonl.read(p)} & {"aihub558", "aihub71833", "pseudo", "dc_pseudo", "dcinside"}
                assert not bad, (p, bad)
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
    ap.add_argument("--with-disc", action="store_true", help="새 공개 차별 데이터(data/disc_public)도 넣기 (08 노트북용)")
    ap.add_argument("--with-more", action="store_true", help="09 노트북용 추가 공개 데이터 (scripts/build_more.py 먼저)")
    a = ap.parse_args()
    main(a.with_mock, a.with_disc, a.with_more)
