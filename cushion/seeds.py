"""1단계: 정상 민원과 요구사항 정답(JSON) 생성."""
from __future__ import annotations

import math
import random

from . import config, prompts
from .llm import LLMTask


def plan_seed_tasks(n_total: int, samples: list[dict], rng: random.Random, per_request: int | None = None,
                    tag: str = "") -> list[LLMTask]:
    """분야는 고르게 돌아가며, 접수 경로·민원인 특성은 무작위로 섞는다.
    tag 는 이어서 만들 때 id 가 겹치지 않게 붙이는 실행 표시."""
    cfg = config.synth()
    per_request = per_request or cfg["seeds"]["per_request"]
    personas = cfg["seeds"]["personas"]
    doms = list(config.domains().values())
    chans = list(config.channels().values())
    schema = prompts.seed_schema()

    tasks = []
    for i in range(math.ceil(n_total / per_request)):
        dom = doms[i % len(doms)]
        chan = rng.choice([c for c in chans if dom["group"] in c["groups"]])
        persona = rng.choice(personas)
        n = min(per_request, n_total - i * per_request)
        examples = rng.sample(samples, k=min(2, len(samples)))
        tasks.append(LLMTask(
            custom_id=f"s{tag}-{dom['id']}-{i:05d}",
            kind="seed",
            system=prompts.SEED_SYSTEM,
            user=prompts.seed_user_prompt(dom, chan, persona, n, examples),
            schema=schema,
            effort=cfg["llm"]["seed_effort"],
            meta={"domain": dom["id"], "channel": chan["id"], "persona": persona, "n": n},
        ))
    return tasks


def records_from_result(task_meta: dict, custom_id: str, data: dict, source: str) -> list[dict]:
    records = []
    for j, c in enumerate(data.get("complaints", [])[: task_meta["n"]]):
        text = (c.get("text") or "").strip()
        if not text or not c.get("requests"):
            continue  # 요구사항이 없는 민원은 학습 정답으로 쓸 수 없음
        records.append({
            "id": f"{custom_id}-{j}",
            "domain": task_meta["domain"],
            "channel": task_meta["channel"],
            "persona": task_meta["persona"],
            "text": text,
            "requests": c["requests"],
            "facts": c.get("facts", []),
            "deadline": c.get("deadline", ""),
            "location": c.get("location", ""),
            "source": source,
        })
    return records
