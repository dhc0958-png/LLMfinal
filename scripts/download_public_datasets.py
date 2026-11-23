"""공개 한국어 혐오표현 데이터셋 내려받기 → data/raw/

  python scripts/download_public_datasets.py            # 전부
  python scripts/download_public_datasets.py kold       # 하나만

라이선스 (사용 전 각 저장소에서 다시 확인하세요)
  - K-MHaS  : CC BY-SA 4.0, 뉴스 댓글 109,692건, 다중 라벨 (GitHub: adlnlp/K-MHaS
              ※ Hugging Face 저장소에는 로딩 스크립트만 있고 실제 데이터는 이 GitHub에 있음)
  - KOLD    : 댓글 40,429건, 공격 유형·대상과 '공격 표현 위치(span)' 라벨 (GitHub: boychaboy/KOLD)
  - UnSmile : 다중 라벨 혐오표현, 상업적 이용은 스마일게이트에 별도 문의 (GitHub: smilegate-ai/korean_unsmile_dataset)
수업 과제(비상업)에서는 사용할 수 있지만, 원본 데이터는 GitHub에 다시 올리지 마세요(.gitignore 처리됨).
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"

GIT_REPOS = {
    # 혐오·욕설 분류 (분류기 학습용)
    "kmhas": "https://github.com/adlnlp/K-MHaS",
    "kold": "https://github.com/boychaboy/KOLD",
    "unsmile": "https://github.com/smilegate-ai/korean_unsmile_dataset",
    "khaters": "https://github.com/ssu-humane/K-HATERS",
    "beep": "https://github.com/kocohub/korean-hate-speech",
    "apeach": "https://github.com/jason9693/APEACH",
    "curse": "https://github.com/2runo/Curse-detection-data",
    "malicious": "https://github.com/ZIZUN/korean-malicious-comments-dataset",
    # 유해 ↔ 중립 문장 쌍 (정화 모델 학습용)
    "kda": "https://github.com/minkyeongjeon/kda",
    "kotox": "https://github.com/leeyejin1231/KOTOX",
    # 존댓말 ↔ 반말 등 문체 변환 쌍 (어조 순화 보조)
    "smilestyle": "https://github.com/smilegate-ai/korean_smile_style_dataset",
}
HF_DATASETS: dict[str, str] = {
    "khaters_hf": "humane-lab/K-HATERS",              # GitHub에는 설명만, 데이터는 여기 (CC BY 4.0)
    "kotox_hf": "ssgyejin/KOTOX",                     # 난독화된 유해 ↔ 중립 문장 쌍
    "kotox_cls_hf": "ssgyejin/KOTOX-classification",  # 난독화 유해 문장 분류
}


def clone(name: str, url: str) -> None:
    dest = RAW / name
    if dest.exists():
        print(f"[{name}] 이미 있음: {dest}")
        return
    if shutil.which("git") is None:
        sys.exit("git 이 필요합니다.")
    print(f"[{name}] git clone {url}")
    # Windows 경로 길이 제한(260자)을 넘는 폴더에서도 받을 수 있게 longpaths 옵션을 켠다
    cmd = ["git", "-c", "core.longpaths=true", "clone", "--depth", "1", url, str(dest)]
    if subprocess.run(cmd).returncode != 0:
        shutil.rmtree(dest, ignore_errors=True)  # 반쯤 받은 폴더를 지워야 다시 시도할 수 있음
        sys.exit(f"[{name}] 다운로드 실패")


def hf_download(name: str, repo_id: str) -> None:
    dest = RAW / name
    if dest.exists():
        print(f"[{name}] 이미 있음: {dest}")
        return
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        sys.exit("huggingface_hub 가 필요합니다: pip install -r requirements.txt")
    print(f"[{name}] Hugging Face {repo_id}")
    snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=str(dest))


def main(names: list[str]) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    wanted = names or [*HF_DATASETS, *GIT_REPOS]
    for name in wanted:
        if name in GIT_REPOS:
            clone(name, GIT_REPOS[name])
        elif name in HF_DATASETS:
            hf_download(name, HF_DATASETS[name])
        else:
            sys.exit(f"알 수 없는 이름: {name} (가능: {', '.join([*HF_DATASETS, *GIT_REPOS])})")
    print(f"\n완료 → {RAW}")
    print("다음: python scripts/build_lexicon.py 로 욕설 후보를 뽑고 검토해 configs/lexicon/ 에 반영합니다.")


if __name__ == "__main__":
    main(sys.argv[1:])
