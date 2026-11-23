"""설정 파일(configs/*.toml) 로딩."""
from __future__ import annotations

import tomllib
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "configs"
DATA_DIR = ROOT / "data"


def _load(name: str) -> dict:
    with open(CONFIG_DIR / name, "rb") as f:
        return tomllib.load(f)


@lru_cache(maxsize=None)
def taxonomy() -> dict:
    return _load("taxonomy.toml")


@lru_cache(maxsize=None)
def templates() -> dict:
    return _load("templates.toml")


@lru_cache(maxsize=None)
def synth() -> dict:
    return _load("synth.toml")


def domains() -> dict[str, dict]:
    return {d["id"]: d for d in taxonomy()["domains"]}


def channels() -> dict[str, dict]:
    return {c["id"]: c for c in taxonomy()["channels"]}


def toxicity_labels() -> list[str]:
    """분류기 다중 라벨 벡터의 순서."""
    return [t["id"] for t in taxonomy()["toxicity"]]


def high_severity_labels() -> list[str]:
    return [t["id"] for t in taxonomy()["toxicity"] if t["severity"] == "high"]


def classifier_labels() -> list[str]:
    """분류기 출력 순서: 유해 라벨 8개 + OFFENSIVE(심각한 유해 표현이 하나라도 있음).
    공개 데이터셋은 대부분 '공격적인가'만 공통으로 표시하므로 OFFENSIVE 를 공통 정답으로 둔다."""
    return toxicity_labels() + ["OFFENSIVE"]


def request_types() -> list[str]:
    return list(taxonomy()["request_types"])


def domain_group(domain_id: str) -> str:
    return domains()[domain_id]["group"]


@lru_cache(maxsize=None)
def lexicon(name: str) -> tuple[str, ...]:
    """configs/lexicon/{name}.txt (공개 데이터에서 뽑아 사람이 고른 목록)를 읽는다.
    파일이 없으면 templates.toml 의 [lexicon] {name}_builtin 을 쓴다."""
    path = CONFIG_DIR / "lexicon" / f"{name}.txt"
    if path.exists():
        words = [w.strip() for w in path.read_text(encoding="utf-8").splitlines()]
        words = [w for w in words if w and not w.startswith("#")]
        if words:
            return tuple(words)
    return tuple(templates()["lexicon"][f"{name}_builtin"])
