"""dataclass 설정을 그대로 명령줄 옵션으로 노출하는 작은 도우미."""
from __future__ import annotations

import argparse
from dataclasses import asdict, fields
from typing import TypeVar

T = TypeVar("T")


def _bool(s: str) -> bool:
    return s.lower() in ("1", "true", "yes", "y")


def parse_into(cls: type[T], description: str, argv: list[str] | None = None) -> T:
    ap = argparse.ArgumentParser(description=description)
    defaults = asdict(cls())
    types = {f.name: f.type for f in fields(cls)}
    for name, value in defaults.items():
        flag = f"--{name.replace('_', '-')}"
        if isinstance(value, list):
            ap.add_argument(flag, nargs="+", default=value)
        elif isinstance(value, bool):
            ap.add_argument(flag, type=_bool, default=value)
        elif value is None:
            ap.add_argument(flag, type=float if "float" in str(types[name]) else int, default=None)
        else:
            ap.add_argument(flag, type=type(value), default=value)
    return cls(**vars(ap.parse_args(argv)))
